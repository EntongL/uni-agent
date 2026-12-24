import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # x is [M, N] with M >= N; diag(i) = log_softmax over row i, column i.
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + i * N + offs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, axis=0)
    logsoftmax = (x - xmax) - tl.log(denom)
    val = tl.sum(tl.where(offs == i, logsoftmax, 0.0), axis=0)
    tl.store(out_ptr + i, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _log_softmax_diag_kernel[(N,)](
            x, out, N, BLOCK_N=BLOCK_N
        )
        return out
