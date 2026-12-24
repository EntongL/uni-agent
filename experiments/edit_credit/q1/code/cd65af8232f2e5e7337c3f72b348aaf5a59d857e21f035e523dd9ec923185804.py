import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    x_ptr, out_ptr,
    B, S, D,
    p,
    NB: tl.constexpr,
):
    # Minimal mechanics probe. If this reaches compute, constexpr S/D arange
    # binds under the harness wrapper; the final candidate can then use
    # arange(0, S) / arange(0, D) for pow2 dims. NB (pow2) is the known-good bound.
    a = tl.arange(0, S)
    b = tl.arange(0, D)
    c = tl.arange(0, NB)
    x = tl.load(x_ptr + a[:, None] * D + b[None, :])
    tl.store(out_ptr + c[None, None, :] * S + a[:, None, None],
             x[:, None, :] + c[None, :, None])


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)
        nb = 1
        while nb < B:
            nb *= 2
        _probe_kernel[(1, 1)](x, out, B, S, D, self.p, NB=nb)
        return out
