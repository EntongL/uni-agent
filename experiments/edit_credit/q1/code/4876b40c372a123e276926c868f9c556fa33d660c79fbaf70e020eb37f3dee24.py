import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosine_sim_kernel(
    x1_ptr,          # *f32, shape (M, N)
    x2_ptr,          # *f32, shape (M, N)
    out_ptr,         # *f32, shape (M,)
    N,               # int, last-dim size
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    a = tl.load(base1 + offs, mask=mask, other=0.0)
    b = tl.load(base2 + offs, mask=mask, other=0.0)

    ea = tl.erf(a)

    num = tl.sum(ea * b, axis=0)
    den_a = tl.sum(ea * ea, axis=0)
    den_b = tl.sum(b * b, axis=0)

    denom = tl.sqrt(den_a) * tl.sqrt(den_b)
    val = num / denom

    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        _erf_cosine_sim_kernel[(M,)](x1, x2, out, N, BLOCK_N=BLOCK_N)
        return out
