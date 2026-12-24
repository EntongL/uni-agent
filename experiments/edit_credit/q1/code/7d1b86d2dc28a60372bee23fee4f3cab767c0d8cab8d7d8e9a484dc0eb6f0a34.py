import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logsoftmax_row_kernel(x_ptr, y_ptr, C, block_size: tl.constexpr):
    """Fused silu(x) -> log_softmax(dim=1) over one [C] row per program.

    Numerically stable in a single pass:
        s  = silu(x) = x / (1 + exp(-x))          (float64, matches fp32 torch)
        e  = exp(s - max_s)
        out = s - max_s - log(sum(e))
    Only silu() needs fp64; softmax's shift/subtract cancel in fp32.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, block_size)
    mask = offs < C
    xb = tl.load(x_ptr + row * C + offs, mask=mask, other=0.0)

    x64 = xb.to(tl.float64)
    s64 = x64 / (1.0 + tl.exp(-x64))

    s32 = s64.to(tl.float32)
    max_s = tl.max(tl.where(mask, s32, float("-inf")), axis=0)
    e32 = tl.exp(s32 - max_s)
    sum_e = tl.sum(tl.where(mask, e32, 0.0), axis=0)
    out32 = s32 - max_s - tl.log(sum_e)
    out = out32.to(tl.float64)

    tl.store(y_ptr + row * C + offs, out.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            row0 = x.unsqueeze(0)
        else:
            row0 = x.reshape(-1, x.shape[-1])
        R, C = row0.shape
        y = torch.empty_like(x)
        yv = y.reshape(-1, C) if x.dim() > 1 else y

        BLOCK = triton.next_power_of_2(C)
        _silu_logsoftmax_row_kernel[(R,)](row0, yv, C, block_size=BLOCK)
        return y
