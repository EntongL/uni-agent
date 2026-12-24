import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr,
                         stride_rm, stride_rn,
                         N, D,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    row = x_ptr + pid * stride_rm + offs * stride_rn
    x = tl.load(row, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    mean = e_sum / N
    out_ptr[pid] = mean


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 0:
            M, N = x.shape
            out = torch.empty(M, dtype=x.dtype, device=x.device)
            stride_rm, stride_rn = N, 1
        else:
            M, N = x.shape
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            stride_rm, stride_rn = 1, M
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_mean_kernel[(M,)](
            x, out, stride_rm, stride_rn, N, self.dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
