import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(
    x_ptr,
    out_ptr,
    M,          # inner feature size (last dim)
    N_ROWS,     # number of rows to reduce over (dim 1)
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    off_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = off_c < M

    base = x_ptr + pid_b * (N_ROWS * M)
    any_pos = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for r in range(N_ROWS):
        off_m = r * M + off_c
        v = tl.load(base + off_m, mask=mask_c, other=0.0)
        e = tl.math.erf(v)
        any_pos += (e > 0.0).to(tl.int32)

    out = any_pos > 0
    tl.store(out_ptr + pid_b * M + off_c, out, mask=mask_c)


def _erf_any_triton(x):
    B, R, C = x.shape
    out = torch.empty((B, C), device=x.device, dtype=torch.bool)
    BLOCK_C = max(triton.next_power_of_2(C), 16)
    grid = (B, triton.cdiv(C, BLOCK_C))
    _erf_any_kernel[grid](x, out, C, R, BLOCK_C=BLOCK_C)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _erf_any_triton(x)
