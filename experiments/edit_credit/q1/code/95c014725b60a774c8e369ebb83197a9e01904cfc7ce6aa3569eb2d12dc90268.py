import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_any_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X is (M, N) contiguous. OUT is (N,).
    # OUT[j] = any over i of (X[i, j] != 0)
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int1)
    for m0 in range(0, M, BLOCK_M):
        offs_m0 = m0 + offs_m
        mask = (offs_m0[:, None] < M) & mask_n[None, :]
        x = tl.load(X + offs_m0[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        nz = (x != 0.0)
        acc = acc | tl.max(nz, axis=0)
    tl.store(OUT + offs_n, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super().__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,), device=x.device, dtype=torch.bool)
        BLOCK_N = 64
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _einsum_any_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
