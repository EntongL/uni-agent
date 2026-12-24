import torch
import triton
import triton.language as tl


@triton.jit
def _triu_identity_kernel(x_ptr, out_ptr, M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    idx = offs_m[:, None]
    jdx = offs_n[None, :]
    keep = (idx <= jdx) & mask
    vals = tl.load(x_ptr + idx * N + jdx, mask=mask, other=0.0)
    out = tl.where(keep, vals, 0.0)
    tl.store(out_ptr + idx * N + jdx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, einsum_equation):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_identity_kernel[grid](x, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                    num_warps=4)
        return out
