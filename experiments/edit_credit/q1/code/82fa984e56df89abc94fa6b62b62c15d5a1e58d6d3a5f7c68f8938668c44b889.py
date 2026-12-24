import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, axis=0)
    logsoftmax = (x - xmax) - tl.log(denom)
    val = tl.sum(tl.where(offs == row, logsoftmax, 0.0), axis=0)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _log_softmax_diag_kernel[(x.shape[0],)](
            x, out, N, BLOCK_N=BLOCK_N
        )
        return out
