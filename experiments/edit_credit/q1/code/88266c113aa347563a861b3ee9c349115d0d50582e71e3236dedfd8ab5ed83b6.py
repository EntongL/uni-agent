import torch
import triton
import triton.language as tl


@triton.jit
def _any_cos_dim1(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # reduce over dim 1 (columns). one program per row
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.int1)
    for n0 in range(0, N, BLOCK_N):
        offs_n_cur = n0 + offs_n
        mask = mask_m[:, None] & (offs_n_cur < N)[None, :]
        ptrs = X + offs_m[:, None] * N + offs_n_cur[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0)
        acc = acc | tl.max((x != 0), axis=1)
    y = tl.cos(tl.where(acc, 1.0, 0.0))
    tl.store(Out + offs_m, y, mask=mask_m)


@triton.jit
def _any_cos_dim0(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # reduce over dim 0 (rows). one program per column
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int1)
    for m0 in range(0, M, BLOCK_M):
        offs_m_cur = m0 + offs_m
        mask = (offs_m_cur < M)[:, None] & mask_n[None, :]
        ptrs = X + offs_m_cur[:, None] * N + offs_n[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0)
        acc = acc | tl.max((x != 0), axis=0)
    y = tl.cos(tl.where(acc, 1.0, 0.0))
    tl.store(Out + offs_n, y, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        if x.dim() != 2:
            x = x.reshape(x.shape[0], -1)
        M, N = x.shape
        if self.input_size == 0:
            out = torch.empty((N,), device=x.device, dtype=torch.float32)
            grid = (triton.cdiv(N, 128),)
            _any_cos_dim0[grid](x, out, M, N, BLOCK_M=128, BLOCK_N=128)
        else:
            out = torch.empty((M,), device=x.device, dtype=torch.float32)
            grid = (triton.cdiv(M, 128),)
            _any_cos_dim1[grid](x, out, M, N, BLOCK_M=128, BLOCK_N=128)
        return out
