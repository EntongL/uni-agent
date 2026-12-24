import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    row_base = x_ptr + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(row_base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=0)
    logsumexp = x_max + tl.log(sum_exp)
    out = tl.log(exp) - tl.log(sum_exp)
    out = tl.abs(out)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            batch, channels, h, w = x.shape
            m = batch * channels
            n = h * w
            x2 = x.view(m, n)
            out2 = out.view(m, n)
        else:
            m, n = x.shape
            x2 = x
            out2 = out
        BLOCK_N = triton.next_power_of_2(n)
        _logsoftmax_abs_kernel[(m,)](
            x2, out2, m, n, BLOCK_N=BLOCK_N,
        )
        return out
