"""Grad-CAM giải thích vùng chú ý của ResNet18."""

import numpy as np
import torch
import torch.nn.functional as F

class GradCAM:
    def __init__(self, model, target_layer) -> None:
        self.model = model
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._forward_handle = target_layer.register_forward_hook(self.save_activation)
        self._backward_handle = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, _module, _inp, out) -> None:
        self.activations = out.detach()

    def save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, class_idx=None) -> np.ndarray:
        self.gradients = None
        self.activations = None
        self.model.eval()
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM không nhận được activation hoặc gradient.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np

    def close(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()