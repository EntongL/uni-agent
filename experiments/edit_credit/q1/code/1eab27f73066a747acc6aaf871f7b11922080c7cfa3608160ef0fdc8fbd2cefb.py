import torch
import triton
import triton.language as tl


@triton.jit
def _log2_clamp_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.log2(x)
    y = tl.maximum(y, 0.0)
    tl.store(OUT + offsets, y, mask=mask)


def _grid_ceil_div(n_elements, BLOCK_SIZE):
    return (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        # Choose a block size large enough to cover the tensor in one program
        # while staying within Triton's power-of-two block constraint.
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_clamp_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
