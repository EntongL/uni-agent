import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tril_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptrs, mask=mask2d, other=0.0)

    isneginf = (x == float("-inf"))
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    res = isneginf & tril_mask

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.empty(shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isneginf_tril_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
