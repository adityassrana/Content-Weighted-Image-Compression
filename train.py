"""
Content-Weighted Image Compression — Training Script.

Two-stage training (Li et al., CVPR 2018, Sec. 3.2.2):
    Stage 1: train encoder + decoder WITHOUT importance map (uniform bits).
    Stage 2: add importance-map network, fine-tune with R-D loss.
             LR schedule 1e-4 -> 1e-5 -> 1e-6.

Usage:
    python train.py --config_path config.yml
"""

import glob
from argparse import ArgumentParser
from typing import Dict

import pytorch_lightning as pl
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import make_grid
from pydantic import BaseModel, Field
import yaml

from models import Decoder, Encoder, generate_mask


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ImageDataset(Dataset):
    """Loads images matching a glob pattern; random (train) or center (val) crop."""

    def __init__(self, glob_pattern: str, patch_size: int, train: bool = True):
        self.image_paths = glob.glob(glob_pattern)
        self.patch_size = patch_size
        if train:
            self.transform = transforms.Compose([
                transforms.RandomCrop(size=patch_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ToTensor(),
            ])
        else:
            # Deterministic validation: center crop, no flips.
            self.transform = transforms.Compose([
                transforms.CenterCrop(size=patch_size),
                transforms.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.image_paths[index])
        # Convert ALL non-RGB modes (L, RGBA, P, CMYK, ...) to RGB
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class Config(BaseModel):
    train_files: str
    val_files: str
    patch_size: int = 128
    lr: float = 1e-4
    batch_size: int = 16
    num_epochs: int = 100
    num_features: int = 64
    importance_levels: int | None = None   # L; default = num_features (n mod L == 0)
    rate_weight: float = 0.0               # gamma in Eq. (8); 0 => Stage 1
    rate_bpp: float = 0.0                  # r0 in bpp; r = r0 * h_imp * w_imp
    rate_target: float | None = None       # explicit r (overrides rate_bpp if set)
    stage1_epochs: int = 0                 # >0: freeze imp-map for first N epochs

    def model_post_init(self, __context):
        # Paper Sec. 5.1: L = 16 for n=64, 32 for n=128
        if self.importance_levels is None:
            self.importance_levels = 16 if self.num_features <= 64 else 32
        # Enforce paper constraint: n mod L == 0
        if self.num_features % self.importance_levels != 0:
            raise ValueError(
                f"num_features ({self.num_features}) must be divisible by "
                f"importance_levels ({self.importance_levels})."
            )


# ---------------------------------------------------------------------------
# Lightning Module
# ---------------------------------------------------------------------------

class AE(pl.LightningModule):
    """Auto-encoder with two-stage training.

    Stage 1 (rate_weight == 0 or epoch < stage1_epochs):
        Encoder/decoder only; uniform bits.
    Stage 2:
        Importance map active; masked code; R-D loss (Eq. 8, 10-11).
    """

    def __init__(self, config: Config):
        super().__init__()
        self.save_hyperparameters()

        self.config = config
        self.use_importance_map = config.rate_weight > 0
        self.encoder = Encoder(
            num_features=config.num_features,
            return_imp_map=self.use_importance_map,
        )
        self.decoder = Decoder(num_features=config.num_features)
        self.recon_loss = nn.MSELoss()

        # Buffer for validation image logging
        self._val_samples = None

    # --- Forward ---

    def forward(self, x: torch.Tensor):
        if self.use_importance_map:
            binary_feats, imp_map = self.encoder(x)
            mask = generate_mask(
                imp_map, self.config.num_features, self.config.importance_levels
            )
            binary_feats = binary_feats * mask           # Eq. (5): c = M(p) ∘ B(e)
            return self.decoder(binary_feats), imp_map
        else:
            binary_feats = self.encoder(x)
            return self.decoder(binary_feats), None

    # --- Training ---

    def _rate_loss(self, imp_map: torch.Tensor, x: torch.Tensor):
        """Eq. (11): L_R = max(0, sum(P) - r), summed over spatial dims per image."""
        # sum over spatial dims only -> per-image scalar, shape (N,)
        rate_per_img = imp_map.sum(dim=(1, 2, 3))        # (N,)

        # r in paper: r0 * h_imp * w_imp  (h_imp, w_imp = imp map spatial size)
        if self.config.rate_target is not None:
            r = self.config.rate_target
        else:
            h_imp, w_imp = imp_map.shape[2], imp_map.shape[3]
            r = self.config.rate_bpp * h_imp * w_imp

        rate_loss = torch.relu(rate_per_img - r).mean()
        avg_bpp = rate_per_img.mean() / (x.shape[2] * x.shape[3])
        return rate_loss, avg_bpp

    def training_step(self, batch, batch_idx):
        x = batch
        # Stage-1 gate: disable importance map loss for first `stage1_epochs`
        in_stage1 = (
            self.config.stage1_epochs > 0
            and self.current_epoch < self.config.stage1_epochs
        )

        x_hat, imp_map = self(x)
        recon = self.recon_loss(x, x_hat)
        self.log("train/recon_loss", recon, prog_bar=True)

        if imp_map is not None and self.config.rate_weight > 0 and not in_stage1:
            rate_loss, avg_bpp = self._rate_loss(imp_map, x)
            self.log("train/rate_loss", rate_loss)
            self.log("train/avg_bpp", avg_bpp)
            loss = recon + self.config.rate_weight * rate_loss
        else:
            loss = recon

        self.log("train/loss", loss, prog_bar=True)
        return loss

    # --- Validation ---

    def validation_step(self, batch, batch_idx):
        x = batch
        x_hat, _ = self(x)
        loss = self.recon_loss(x, x_hat)
        psnr = -10.0 * torch.log10(loss + 1e-10)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/psnr", psnr, prog_bar=True, sync_dist=True)

        # Cache first batch for visualization
        if self._val_samples is None:
            self._val_samples = (x.detach().cpu(), x_hat.detach().cpu())
        return {"x": x, "x_hat": x_hat}

    def on_validation_epoch_end(self):
        if self._val_samples is None:
            return
        x, x_hat = self._val_samples
        grid_orig = make_grid(x[:8], nrow=4)
        grid_recon = make_grid(x_hat[:8], nrow=4)
        if self.logger and hasattr(self.logger, "experiment"):
            self.logger.experiment.add_image("val/original", grid_orig, self.current_epoch)
            self.logger.experiment.add_image("val/reconstructions", grid_recon, self.current_epoch)
        # reset for next epoch
        self._val_samples = None

    # --- Data ---

    def train_dataloader(self):
        ds = ImageDataset(self.config.train_files, self.config.patch_size, train=True)
        return DataLoader(
            ds, batch_size=self.config.batch_size, shuffle=True,
            num_workers=4, persistent_workers=True, pin_memory=True,
        )

    def val_dataloader(self):
        ds = ImageDataset(self.config.val_files, self.config.patch_size, train=False)
        return DataLoader(
            ds, batch_size=self.config.batch_size, shuffle=False,
            num_workers=4, persistent_workers=True, pin_memory=True,
        )

    # --- Optimizer & Scheduler ---

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr)
        # Paper Sec. 3.2.2: 1e-4 -> 1e-5 -> 1e-6 (three equal thirds)
        step = max(1, self.config.num_epochs // 3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step, gamma=0.1)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config_path", default="config.yml")
    args = parser.parse_args()

    with open(args.config_path) as f:
        config_dict: Dict = yaml.safe_load(f)
    config = Config.model_validate(config_dict)

    model = AE(config)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=config.num_epochs,
        check_val_every_n_epoch=1,
        precision="16-mixed",
    )
    trainer.fit(model)