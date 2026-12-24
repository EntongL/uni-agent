import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr,
    out_ptr,
    rows,
    C,
    row_stride,
    BLOCK_C: tl.constexpr,
):
    # Controlled probe: reduce over the first (contiguous) axis, length C=64.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for row in range(pid, rows, num_progs):
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        x = tl.load(x_ptr + row * row_stride + offs, mask=mask, other=float("-inf"))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        lse = tl.log(tl.sum(e, axis=0))
        logsoftmax = x - m - lse
        tl.store(out_ptr + row * row_stride + offs, tl.abs(logsoftmax), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        C = x.shape[0]
        rows = x.numel() // C
        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_abs_kernel[(256,)](
            x,
            out,
            rows,
            C,
            C,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
