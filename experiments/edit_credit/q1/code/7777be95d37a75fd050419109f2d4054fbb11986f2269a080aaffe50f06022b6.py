import torch
import triton
import triton.language as tl


@triton.jit
def _any_logsumexp_kernel(x_ptr, out_ptr, M, N, dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if dim == 0:
        # reduce over M (rows), output is scalar
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        any_val = tl.zeros([BLOCK_N], dtype=tl.int32)
        for m0 in range(0, M, BLOCK_M):
            mask_m = (m0 + offs_m) < M
            mask_n = offs_n < N
            mask = mask_m[:, None] & mask_n[None, :]
            tile = tl.load(x_ptr + (m0 + offs_m)[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
            any_val += tl.sum(tl.where(tile != 0, 1, 0), axis=0)
        any_result = tl.where(any_val > 0, 1.0, 0.0)
        result = tl.log(tl.exp(any_result).sum())
        tl.store(out_ptr, result)
    else:
        # reduce over N (cols), output is scalar
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        any_val = tl.zeros([BLOCK_M], dtype=tl.int32)
        for n0 in range(0, N, BLOCK_N):
            mask_m = offs_m < M
            mask_n = (n0 + offs_n) < N
            mask = mask_m[:, None] & mask_n[None, :]
            tile = tl.load(x_ptr + offs_m[:, None] * N + (n0 + offs_n)[None, :], mask=mask, other=0.0)
            any_val += tl.sum(tl.where(tile != 0, 1, 0), axis=1)
        any_result = tl.where(any_val > 0, 1.0, 0.0)
        result = tl.log(tl.exp(any_result).sum())
        tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 128
        if self.dim == 0:
            grid = (1,)
        else:
            grid = (1,)
        _any_logsumexp_kernel[grid](x, out, M, N, self.dim, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
