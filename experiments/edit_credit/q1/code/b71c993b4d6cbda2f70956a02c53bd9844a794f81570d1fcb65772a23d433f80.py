import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_row_desc_inplace_kernel(x_ptr, N, NLOG, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = r * N + cols
    for s in tl.range(1, NLOG + 1):
        for k in tl.range(s + 1, 1, -1):
            S = 1 << (k - 1)
            d = 1 << (k - 2)
            DIR = 1 if ((s & k) != 0) else 0
            xa = tl.load(x_ptr + base)
            xb = tl.load(x_ptr + base + d * N)
            big = tl.maximum(xa, xb)
            small = tl.minimum(xa, xb)
            lo = (cols % (2 * S)) < S
            xa_n = tl.where(DIR == 0, tl.where(lo, small, big), tl.where(lo, big, small))
            xb_n = tl.where(DIR == 0, tl.where(lo, big, small), tl.where(lo, small, big))
            if k == 1:
                tl.store(x_ptr + base, xa_n)
            else:
                tl.store(x_ptr + base, xa_n)
                tl.store(x_ptr + base + d * N, xb_n)


@triton.jit
def _apply_elu_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    off = r * N + cols
    xv = tl.load(x_ptr + off)
    ev = xv * tl.where(xv > 0, 1.0, tl.exp(xv) - 1.0)
    tl.store(out_ptr + off, ev)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        R = xf.shape[0]
        N = xf.shape[1]
        assert N == self.k, f"only supports k==N last dim (k={self.k}, N={N})"
        NLOG = int(N.bit_length() - 1)
        assert (1 << NLOG) == N
        out = torch.empty_like(xf)
        _sort_row_desc_inplace_kernel[(R,)](xf, N, NLOG, BLOCK_N=N)
        _apply_elu_kernel[(R,)](xf, out, N, BLOCK_N=N)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128]
