import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sign_kernel(X, OUT, N, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    out = tl.where(x < 0.0, 1.0, tl.where(x > 0.0, 0.0, 1.0 - 2.0 * tl.abs(x)))
    tl.store(OUT + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        if isinstance(self.scale_factor, (tuple, list)):
            interp = F.interpolate(x, scale_factor=tuple(self.scale_factor), mode=self.mode,
                                   align_corners=self.align_corners)
        else:
            interp = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode,
                                   align_corners=self.align_corners)
        dev = interp.device
        if not isinstance(dev, str) or dev.startswith('npu'):
            x_cpu = x.cpu()
            if isinstance(self.scale_factor, (tuple, list)):
                iv = F.interpolate(x_cpu, scale_factor=tuple(self.scale_factor), mode=self.mode,
                                   align_corners=self.align_corners)
            else:
                iv = F.interpolate(x_cpu, scale_factor=self.scale_factor, mode=self.mode,
                                   align_corners=self.align_corners)
            iv = iv.contiguous()
            n = iv.numel()
            buf = torch.empty(n, device='cpu', dtype=torch.float32)
            _sign_kernel[(triton.cdiv(n, 256),)](iv, buf, n, BM=256)
            buf = buf.reshape(iv.shape).to(dev)
        else:
            n = interp.numel()
            flat = interp.contiguous().view(-1)
            buf = torch.empty(n, device=dev, dtype=torch.float32)
            _sign_kernel[(triton.cdiv(n, 1024),)](flat, buf, n, BM=1024)
            buf = buf.view(interp.shape)
        return buf
