import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    log_softmax = x - x_max - tl.log(e_sum)
    # F.gelu with approximate='none': 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    gelu = 0.5 * log_softmax * (1.0 + tl.erf(log_softmax * inv_sqrt2))
    out_base = out_ptr + row * N
    tl.store(out_base + offs, gelu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
