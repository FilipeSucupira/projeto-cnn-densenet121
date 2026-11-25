"""Grad-CAM (Selvaraju et al., 2017) compatível com DenseNet-121, base congelada e ReLU inplace."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM seguro para modelos com base congelada ou camadas com ReLU(inplace=True).

    Para DenseNet-121 do torchvision, recomenda-se `target_layer = model.features.norm5`
    (ou `model.features.denseblock4`).
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, _module, _inputs, output: torch.Tensor) -> None:
        self._acts = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._grads = grad.detach()

    def remove(self) -> None:
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args) -> None:
        self.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, float]:
        """Calcula mapa Grad-CAM para `x` de shape `(1, C, H, W)`.

        Retorna `(heatmap HxW em [0, 1], class_idx_investigada, score_softmax)`.
        """
        self.model.eval()
        self._acts = None
        self._grads = None

        # Garantir gradiente no grafo mesmo quando toda a base convolucional está congelada
        x_in = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x_in)
            probs = logits.softmax(dim=1)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()

        if self._acts is None or self._grads is None:
            raise RuntimeError(
                "Não foi possível capturar ativações/gradientes na target_layer. "
                "Verifique se a camada pertence ao forward do modelo."
            )

        acts = self._acts.detach()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        denom = cam.max().item()
        if denom > 1e-8:
            cam = cam / denom
        return cam.cpu().numpy(), class_idx, float(probs[0, class_idx].item())


def overlay_cam(rgb_img: np.ndarray, cam_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Sobrepõe mapa Grad-CAM (`[0, 1]`) sobre imagem RGB (`[0, 1]`, shape HxWx3)."""
    import matplotlib.cm as cm

    heatmap = cm.jet(cam_map)[..., :3]
    blended = (1.0 - alpha) * rgb_img + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)
