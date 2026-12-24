import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(X_ptr, Out_ptr, K, R, stride_out, BLOCK_SIZE: tl.constexpr):
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    ptrs = X_ptr + offs * stride_out + j
    vals = tl.load(ptrs, mask=mask)
    mean = tl.sum(vals, 0) / K
    d = vals - mean
    ss = tl.sum(d * d, 0)
    var = ss / (K - 1)
    std = tl.sqrt(var)
    res = tl.sin(std)
    tl.store(Out_ptr + j, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        if dim == 0:
            K = x.shape[0]
            R = x.shape[1]
            out = torch.empty((R,), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(K)
            _std_sin_kernel[(R,)](x, out, K, R, x.stride(0), BLOCK_SIZE=BLOCK)
        else:
            K = x.shape[1]
            R = x.shape[0]
            out = torch.empty((R,), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(K)
            _std_sin_kernel[(R,)](x, out, K, R, x.stride(1), BLOCK_SIZE=BLOCK)
        return out
