import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr,
    out_ptr,
    num_rows,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_rows:
        base = row * C
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        x = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf"))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        lse = tl.log(tl.sum(e, axis=0))
        logsoftmax = x - m - lse
        tl.store(out_ptr + base + offs, tl.abs(logsoftmax), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        C = x.shape[-1]
        num_rows = x.numel() // C
        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_abs_kernel[(num_rows,)](
            x,
            out,
            num_rows,
            C,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
