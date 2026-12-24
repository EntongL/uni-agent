import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(X, S, OUT, BINS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    xv = tl.load(X + offs)
    v = xv + S
    inr = (v >= 0.0) & (v <= 1.0)
    bidx = tl.where(inr, tl.floor(v * BINS), 0.0)
    bidx = tl.minimum(bidx, BINS - 1)
    c = tl.where(inr, 1.0, 0.0)
    tl.atomic_add(OUT + bidx, c)
    tl.store(OUT + offs, v, mask=offs < BINS)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        dev = x.device
        out = torch.zeros((10,), device=dev, dtype=torch.float32)
        if x.dim() == 1:
            x1 = x.reshape(1, -1)
            cols = x.numel()
            _add_histc_kernel[(1, triton.cdiv(cols, 1024))](x1, self.add_scalar, out, BINS=10, BLOCK=1024)
        else:
            rows = x.shape[0]
            cols = x.numel() // rows
            _add_histc_kernel[(rows, triton.cdiv(cols, 1024))](x, self.add_scalar, out, BINS=10, BLOCK=1024)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
