import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_k11_kernel(X, S, OUT, BINS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    v = (x + S).to(tl.float32)
    inr = (v >= 0.0) & (v <= 1.0)
    bidx = tl.where(inr, tl.floor(v * BINS).to(tl.float32), 0.0)
    bidx = tl.minimum(bidx, (BINS - 1).to(tl.float32))
    c = tl.where(inr, 1.0, 0.0)
    tl.atomic_add(OUT + bidx, c)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        n = x.numel()
        dev = x.device
        BINS = 10
        out = torch.zeros((BINS,), device=dev, dtype=torch.float32)
        BLOCK = 1024
        if x.dim() == 1:
            x1 = x.reshape(1, -1)
            _histc_k11_kernel[(triton.cdiv(n, BLOCK),)](x1, self.add_scalar, out, BINS=BINS, BLOCK=BLOCK)
        else:
            rows = x.shape[0]
            cols = n // rows
            _histc_k11_kernel[(rows, triton.cdiv(cols, BLOCK))](x, self.add_scalar, out, BINS=BINS, BLOCK=BLOCK)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
