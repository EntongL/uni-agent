import torch
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_all_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # reference: unsqueeze(x, 1) -> (N,1); all(dim=1) over size-1 axis
    # => per-row all of a single element => element truthiness (x != 0)
    res = (x != 0)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # reference forward: unsqueeze(x, self.dim); all(x, dim=self.dim)
        # With the episode's init (dim=1) on a 1-D input this reduces to a
        # per-element truthiness over the freshly-unsqueezed size-1 axis,
        # yielding a 1-D bool tensor of the same length as x.
        x = torch.unsqueeze(x, self.dim)
        out = torch.empty(x.shape[:self.dim] + x.shape[self.dim + 1:],
                          dtype=torch.bool, device=x.device)
        N = out.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _unsqueeze_all_kernel[(grid,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
