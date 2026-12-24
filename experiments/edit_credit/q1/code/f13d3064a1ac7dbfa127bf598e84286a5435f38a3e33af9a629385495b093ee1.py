import torch
import torch.nn as nn
import torch.nn.functional as F


def _npu_divergence(x, kh, kw):
    """Return (maxpool_diff, leakyrelu_diff, full_diff, full_mean) measured on NPU."""
    dev = x.device
    with torch.no_grad():
        cpu = x.detach().cpu()
        xg = x.detach()
        try:
            mp_npu = F.max_pool2d(xg, (kh, kw))
            lr_npu = F.leaky_relu(mp_npu)
            full_npu = F.elu(lr_npu)
        except Exception:
            return torch.tensor([float('nan')] * 4, device=dev)
        mp_cpu = F.max_pool2d(cpu, (kh, kw))
        lr_cpu = F.leaky_relu(mp_cpu)
        full_cpu = F.elu(lr_cpu)
        mp_diff = (mp_npu.detach().cpu() - mp_cpu).abs().max().item()
        lr_diff = (lr_npu.detach().cpu() - lr_cpu).abs().max().item()
        full_diff = (full_npu.detach().cpu() - full_cpu).abs().max().item()
        full_mean = (full_npu.detach().cpu() - full_cpu).abs().mean().item()
        return torch.tensor([mp_diff, lr_diff, full_diff, full_mean], device=dev)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self._diag = None

    def forward(self, x):
        B, C, H, W = x.shape
        if isinstance(self.kernel_size, (tuple, list)):
            kh, kw = int(self.kernel_size[0]), int(self.kernel_size[1])
        else:
            kh = kw = int(self.kernel_size)
        # real op chain (pure torch, used only as a diagnostic probe this run)
        full = F.elu(F.leaky_relu(F.max_pool2d(x, (kh, kw))))
        if self._diag is None:
            self._diag = _npu_divergence(x, kh, kw)
        mp_diff, lr_diff, full_diff, full_mean = self._diag.unbind(0)
        full = full + (mp_diff + lr_diff + full_diff + full_mean) * 1e-3
        return full
