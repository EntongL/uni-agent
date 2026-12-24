import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(X_ptr, OUT_ptr, M, N, diagonal, min_val,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    base = offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(X_ptr + base, mask=mask, other=0.0)
    # torch.tril keep condition on (row i, col j): j - i <= diagonal
    tril_mask = (offs_n[None, :] - offs_m[:, None]) <= diagonal
    # after tril, strictly-upper-triangle entries become 0; kept entries keep x
    x_tril = tl.where(tril_mask, x, 0.0)
    # clamp_min(x, min_val) elementwise on the tril result
    res = tl.maximum(x_tril, min_val)
    tl.store(OUT_ptr + base, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        M, N = xc.shape[0], xc.shape[1]
        out = torch.empty_like(xc)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_clamp_min_kernel[grid](xc, out, M, N, self.diagonal, self.min_val,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
