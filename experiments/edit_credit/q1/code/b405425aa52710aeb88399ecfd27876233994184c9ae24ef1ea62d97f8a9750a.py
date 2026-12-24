import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs * (N + 1), mask=mask)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sq = torch.squeeze(x)
        M, N = sq.shape[0], sq.shape[1]
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _diag_kernel[grid](sq, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
