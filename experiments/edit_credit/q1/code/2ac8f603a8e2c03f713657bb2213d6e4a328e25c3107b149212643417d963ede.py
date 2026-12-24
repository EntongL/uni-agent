import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    """Row-major gather of the upper-triangular (col >= row) elements of an
    M x N tensor, reproducing masked_select(x, triu(ones_like(x)) == 1).

    Output element flat index k maps to source (row, col) with
        row = k // N
        col = row + (k - row * (row + 1) // 2)
    """
    k = tl.program_id(0)
    row = k // N
    col = row + (k - (row * (row + 1)) // 2)
    val = tl.load(X + row * N + col)
    tl.store(Out + k, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = x.shape[1]
        C = N * M - M * (M - 1) // 2
        out = torch.empty(C, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(1, triton.next_power_of_2(C))
        _triu_masked_select_kernel[(C,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
