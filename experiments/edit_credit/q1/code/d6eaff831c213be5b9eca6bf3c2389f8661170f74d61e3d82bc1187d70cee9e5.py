import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosine_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    a = tl.load(x1_ptr + row * N + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + row * N + offs, mask=mask, other=0.0)
    erf_val = tl.math.erf(a)
    dot = tl.sum(erf_val * b, axis=0)
    norm_a = tl.sqrt(tl.sum(erf_val * erf_val, axis=0))
    norm_b = tl.sqrt(tl.sum(b * b, axis=0))
    result = dot / (norm_a * norm_b + 1e-12)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty(x1.shape[0], device=x1.device, dtype=x1.dtype)
        N = x1.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _erf_cosine_kernel[(x1.shape[0],)](x1, x2, out, N, BLOCK_N=BLOCK_N)
        return out
