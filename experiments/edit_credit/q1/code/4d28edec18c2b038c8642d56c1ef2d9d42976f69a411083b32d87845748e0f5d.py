import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    # X is the squeezed 2D matrix of shape (N, N).
    # Out is a 1D tensor of shape (N,).  Extract the main diagonal.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs * (N + 1), mask=mask)
    tl.store(Out + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        N = x.shape[0]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _diag_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
