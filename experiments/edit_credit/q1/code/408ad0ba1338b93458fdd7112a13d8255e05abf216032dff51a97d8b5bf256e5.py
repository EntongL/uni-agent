import torch
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_all_kernel(X, OUT, numel, BLOCK_SIZE: tl.constexpr):
    # x2 = x.unsqueeze(dim) then y = x2.all(dim) -> elementwise broadcast over the
    # added size-1 axis; per source element it reduces to a truthiness test
    # (torch.all over a size-1 axis == logical_and of one value == x != 0).
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(X + offs, mask=mask)
    yv = (xv != 0).to(tl.int8)
    tl.store(OUT + offs, yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.unsqueeze(self.dim)
        # y = x2.all(self.dim) reduces over the size-1 axis we just inserted, so the
        # result has exactly x's original shape and dtype bool (torch.all semantics).
        numel = x.numel()
        out = torch.empty((numel,), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _unsqueeze_all_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(torch.bool).reshape(tuple(x.shape))
