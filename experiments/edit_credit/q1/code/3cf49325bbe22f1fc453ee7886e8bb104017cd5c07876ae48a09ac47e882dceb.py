import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, out_ptr, mean_ptr, M, N, mean_dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is logically [M, N] (row-major). M = batch, N = rest.
    if mean_dim == 0:
        # reduce over M -> out shape [N]
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            acc += tl.sum(x, axis=0)
        result = acc / M
        tl.store(out_ptr + offs_n, result, mask=mask_n)
    else:
        # reduce over N -> out shape [M]
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        acc = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            acc += tl.sum(x, axis=1)
        result = acc / N
        tl.store(out_ptr + offs_m, result, mask=mask_m)


@triton.jit
def _add_mean_kernel(out_ptr, mean_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(out_ptr + offs, mask=mask, other=0.0)
    m = tl.load(mean_ptr)
    tl.store(out_ptr + offs, val + m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # nn.Flatten() -> [shape[0], prod(shape[1:])]
        M = shape[0]
        N = 1
        for s in shape[1:]:
            N *= s
        if self.mean_dim == 0:
            n_out = N
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(N, 64),)
            _flatten_mean_kernel[grid](x, out, self.mean, M, N, self.mean_dim, BLOCK_M=16, BLOCK_N=64)
        else:
            n_out = M
            out = torch.empty((M,), dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(M, 16),)
            _flatten_mean_kernel[grid](x, out, self.mean, M, N, self.mean_dim, BLOCK_M=16, BLOCK_N=128)
        _add_mean_kernel[(triton.cdiv(n_out, 128),)](out, self.mean, n_out, BLOCK=128)
        return out
