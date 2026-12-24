import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(X, OUT, S2, S3, N, BLOCK_SIZE: tl.constexpr):
    # X is the raw 4-D input (1, 1, N, N). After squeezing the two unit
    # dimensions the logical 2-D matrix has element (i, j) at flat offset
    # i * S2 + j * S3. The main diagonal is (i, i).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs * (S2 + S3), mask=mask)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0, s1, s2, s3 = x.stride()
        n = x.size(2)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _squeeze_diag_kernel[grid](x, out, s2, s3, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
