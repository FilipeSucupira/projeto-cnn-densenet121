"""Construção, congelamento/descongelamento, treino, avaliação e checkpoint da DenseNet-121."""
from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet121_Weights

from src.metrics import compute_metrics


def build_densenet121(
    num_classes: int = 14,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> tuple[nn.Module, DenseNet121_Weights | None]:
    """Carrega DenseNet-121 (ImageNet1K_V1) e substitui o classificador para `num_classes`."""
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features  # 1024 na DenseNet-121
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model, weights


def freeze_backbone(model: nn.Module) -> None:
    """Congela 100% da base convolucional (`features`) e mantém apenas `classifier` treinável."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_densenet_blocks(model: nn.Module, block_names: list[str] | None = None) -> None:
    """Descongela blocos específicos de `model.features` (ou todos se `block_names=None`).

    Nomes válidos na DenseNet-121:
    `conv0`, `norm0`, `denseblock1`, `transition1`, `denseblock2`, `transition2`,
    `denseblock3`, `transition3`, `denseblock4`, `norm5`.
    """
    freeze_backbone(model)
    if block_names is None:
        for p in model.features.parameters():
            p.requires_grad = True
        return
    for name, module in model.features.named_children():
        if name in block_names:
            for p in module.parameters():
                p.requires_grad = True


def count_parameters(model: nn.Module) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(frozen),
        "trainable_pct": round(100.0 * trainable / total, 2) if total else 0.0,
    }


def _set_train_mode(model: nn.Module, freeze_backbone_bn: bool) -> None:
    """Mantém BatchNorms congelados em eval() para não corromper estatísticas do ImageNet."""
    model.train()
    if freeze_backbone_bn:
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                has_trainable = any(p.requires_grad for p in module.parameters())
                if not has_trainable:
                    module.eval()


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    freeze_backbone_bn: bool = True,
) -> tuple[float, dict[str, float]]:
    _set_train_mode(model, freeze_backbone_bn=freeze_backbone_bn)
    running_loss = 0.0
    n_samples = 0
    y_true_all: list[int] = []
    y_pred_all: list[int] = []

    for batch in loader:
        xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        bs = xb.size(0)
        running_loss += loss.item() * bs
        n_samples += bs
        y_true_all.extend(yb.detach().cpu().tolist())
        y_pred_all.extend(logits.argmax(dim=1).detach().cpu().tolist())

    avg_loss = running_loss / max(n_samples, 1)
    metrics = compute_metrics(y_true_all, y_pred_all)
    return avg_loss, metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Avalia modelo sem calcular gradientes e retorna loss, métricas, predições e scores."""
    model.eval()
    running_loss = 0.0
    n_samples = 0
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    probs_all: list[np.ndarray] = []
    meta_all: list[str] = []

    for batch in loader:
        xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        probs = logits.softmax(dim=1).cpu().numpy()

        bs = xb.size(0)
        running_loss += loss.item() * bs
        n_samples += bs
        y_true_all.extend(yb.cpu().tolist())
        y_pred_all.extend(probs.argmax(axis=1).tolist())
        probs_all.append(probs)
        if len(batch) > 2:
            meta_all.extend(list(batch[2]))

    avg_loss = running_loss / max(n_samples, 1)
    metrics = compute_metrics(y_true_all, y_pred_all)
    return {
        "loss": float(avg_loss),
        "metrics": metrics,
        "y_true": np.array(y_true_all, dtype=int),
        "y_pred": np.array(y_pred_all, dtype=int),
        "probs": np.concatenate(probs_all, axis=0) if probs_all else np.empty((0, 0)),
        "rel_paths": meta_all,
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), **metadata}
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    num_classes = len(ckpt["class_to_idx"])
    dropout = ckpt.get("dropout", 0.3)
    model, _ = build_densenet121(num_classes=num_classes, dropout=dropout, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def fit_model(
    model: nn.Module,
    train_loader,
    val_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 15,
    scheduler=None,
    selection_metric: str = "f1_macro",
    patience: int | None = 5,
    freeze_backbone_bn: bool = True,
    checkpoint_path: str | Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Treina o modelo registrando histórico por época e salva o melhor checkpoint na validação."""
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = deepcopy(model.state_dict())
    best_val_metrics: dict[str, float] = {}
    epochs_no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        tr_loss, tr_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, freeze_backbone_bn=freeze_backbone_bn
        )
        val_out = evaluate_model(model, val_loader, criterion, device)
        val_loss = val_out["loss"]
        val_metrics = val_out["metrics"]
        ep_time = time.perf_counter() - ep_t0

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics[selection_metric])
            else:
                scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "train_f1_macro": tr_metrics["f1_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "train_acc": tr_metrics["accuracy"],
            "val_acc": val_metrics["accuracy"],
            "val_bal_acc": val_metrics["balanced_accuracy"],
            "lr": current_lr,
            "epoch_time_s": round(ep_time, 2),
        }
        history.append(row)

        score = val_metrics[selection_metric]
        improved = (score > best_score + 1e-6) or (
            abs(score - best_score) <= 1e-6 and val_loss < best_val_loss
        )
        marker = ""
        if improved:
            best_score = score
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            best_val_metrics = dict(val_metrics)
            epochs_no_improve = 0
            marker = " *best*"
        else:
            epochs_no_improve += 1

        print(
            f"Época {epoch:02d}/{epochs:02d} ({ep_time:4.1f}s) | "
            f"tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} | "
            f"tr_f1={tr_metrics['f1_macro']:.4f} val_f1={val_metrics['f1_macro']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} | lr={current_lr:.1e}{marker}"
        )

        if patience is not None and epochs_no_improve >= patience:
            print(f"Early stopping acionado na época {epoch} (sem melhora em {patience} épocas).")
            break

    total_time = round(time.perf_counter() - t_start, 2)
    model.load_state_dict(best_state)

    result = {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_val_metrics,
        "total_train_time_s": total_time,
        "param_summary": count_parameters(model),
    }

    if checkpoint_path is not None:
        meta = dict(extra_metadata or {})
        meta.update({
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_metrics": best_val_metrics,
            "total_train_time_s": total_time,
            "param_summary": result["param_summary"],
            "history": history,
        })
        save_checkpoint(checkpoint_path, model, meta)
        print(f"Melhor checkpoint salvo em: {checkpoint_path} (época {best_epoch}, val_{selection_metric}={best_score:.4f})")

    return result
