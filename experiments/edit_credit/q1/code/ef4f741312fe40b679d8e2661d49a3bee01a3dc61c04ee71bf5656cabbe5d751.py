import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_any_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X is (M, N) contiguous. OUT is (M,).
    # OUT[i] = any over j of (X[i, j] != 0)
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.int1)
    for n0 in range(0, N, BLOCK_N):
        offs_n0 = n0 + offs_n
        mask = mask_m[:, None] & (offs_n0[None, :] < N)
        x = tl.load(X + offs_m[:, None] * N + offs_n0[None, :], mask=mask, other=0.0)
        nz = (x != 0.0)
        acc = acc | tl.max(nz, axis=1)
    tl.store(OUT + offs_m, acc, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super().__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _einsum_any_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
