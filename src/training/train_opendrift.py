"""Training entry points for OpenDrift ensemble datasets."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

from src.data.data_sources import ensure_dataset
from src.models.full_model import PhysicsGuidedTransformerLBEBM
from src.training.checkpointing import load_checkpoint
from src.training.trainer import Trainer
from src.utils.device import get_device
from src.utils.seed import set_seed


def _apply_finetune_mode(model: torch.nn.Module, mode: str) -> None:
    if mode == "freeze_encoder_finetune_lbebm":
        for module in [model.encoder, model.plan, model.decoder]:
            for param in module.parameters():
                param.requires_grad = False
    elif mode == "freeze_lbebm_finetune_decoder":
        for module in [model.ebm, model.posterior]:
            for param in module.parameters():
                param.requires_grad = False
    elif mode in {"train_opendrift_only", "full_finetune", "pretrain_synthetic_then_finetune_opendrift"}:
        return
    else:
        raise ValueError(f"Unsupported OpenDrift training mode: {mode}")


def train_with_opendrift(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train or fine-tune the L-CEBM on ensemble-level OpenDrift-style data."""
    set_seed(int(cfg.get("seed", 42)))
    ensure_dataset(cfg)
    device = get_device(cfg.get("device", "auto"))
    model = PhysicsGuidedTransformerLBEBM(cfg).to(device)
    mode = str(cfg["training"].get("mode", "train_opendrift_only"))
    checkpoint_in = cfg["training"].get("checkpoint_in")
    if checkpoint_in:
        ckpt = Path(checkpoint_in)
        if ckpt.exists():
            load_checkpoint(ckpt, model, device)
    _apply_finetune_mode(model, mode)
    history = Trainer(cfg, model, device).fit()
    checkpoint_out = cfg["training"].get("checkpoint_out")
    if checkpoint_out:
        best_src = Path(cfg["training"]["save_dir"]) / "best.pt"
        best_dst = Path(checkpoint_out)
        best_dst.parent.mkdir(parents=True, exist_ok=True)
        if best_src.exists():
            shutil.copyfile(best_src, best_dst)
    dataset_meta = {}
    dataset_meta_path = Path(cfg["data"]["root"]) / "metadata.json"
    if dataset_meta_path.exists():
        try:
            dataset_meta = json.loads(dataset_meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            dataset_meta = {}
    summary = {
        "mode": mode,
        "checkpoint_out": str(Path(checkpoint_out) if checkpoint_out else Path(cfg["training"]["save_dir"]) / "best.pt"),
        "history_keys": list(history.keys()),
        "dataset_label": dataset_meta.get("dataset_label"),
        "num_real_cases": dataset_meta.get("num_real_cases"),
        "num_fallback_cases": dataset_meta.get("num_fallback_cases"),
    }
    Path(cfg["training"]["save_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["training"]["save_dir"]) / "opendrift_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
