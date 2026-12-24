import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr,
    out_ptr,
    rows,
    D,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row < rows:
        offs = tl.arange(0, BLOCK_C)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=float("-inf"))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        lse = tl.log(tl.sum(e, axis=0))
        logsoftmax = x - m - lse
        tl.store(out_ptr + row * D + offs, tl.abs(logsoftmax), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        D = x.shape[1]
        rows = x.numel() // D
        BLOCK_C = triton.next_power_of_2(D)
        _logsoftmax_abs_kernel[(rows,)](
            x,
            out,
            rows,
            D,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
