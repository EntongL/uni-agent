import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(X, Out, N, R, C, BLOCK_SIZE: tl.constexpr):
    # X is the contiguous input of shape (..., R, C) where R * C == N * N
    # (leading dims are all size 1, i.e. already squeezed to (N, N)).
    # Out is a 1D tensor of shape (N,).  Extract the main diagonal.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # diag element i lives at flat offset i * C + i == i * (C + 1)
    vals = tl.load(X + offs * (C + 1), mask=mask)
    tl.store(Out + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        # torch.squeeze(x) collapses every size-1 dimension.  The last two
        # remaining dims form the square matrix whose diagonal we return.
        non_one = [d for d in shape if d != 1]
        N = non_one[0]
        C = shape[-1]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _squeeze_diag_kernel[(1,)](x, out, N, 0, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
