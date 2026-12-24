import torch
import triton
import triton.language as tl


@triton.jit
def _log2_clamp0_elementwise(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    lg = tl.log2(x)
    res = tl.maximum(lg, tl.zeros_like(lg))
    tl.store(Y + offsets, res, mask=mask)


def _elementwise_launch(x: torch.Tensor, out: torch.Tensor):
    n_elements = x.numel()
    BLOCK_SIZE = 128
    # Grid covering every element; safe for the small test shape and larger too.
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _log2_clamp0_elementwise[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.reshape(-1)
        out = torch.empty_like(x_in)
        _elementwise_launch(x_in, out)
        return out.reshape(x.shape)
