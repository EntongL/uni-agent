import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_remainder_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    xv = tl.load(x_ptr + offsets, mask=mask)
    yv = tl.load(y_ptr + offsets, mask=mask)

    mx = tl.maximum(xv, yv)
    # torch.remainder for floats uses fmod semantics: sign of dividend.
    res = mx % 2.0

    tl.store(out_ptr + offsets, res, mask=mask)


def _numel_like_shape(x):
    # Flatten semantics: we treat tensors as contiguous 1-D for this op.
    return int(x.numel())


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        n_elements = x.numel()

        out = torch.empty_like(x, dtype=torch.float32)

        # Ensure float32 math; inputs here are float32 already.
        xf = x if x.dtype == torch.float32 else x.to(torch.float32)
        yf = y if y.dtype == torch.float32 else y.to(torch.float32)

        if n_elements == 0:
            return out

        # Choose a block size and a grid that covers all elements.
        BLOCK_SIZE = 128
        # grid covers the flattened element count; cap programs safely.
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        grid = (total_blocks,)

        _maximum_remainder_kernel[grid](xf, yf, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
