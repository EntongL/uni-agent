import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, total_elements, half_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a tile of the output (half of input)
    out_offset = pid * BLOCK
    # Load first half and second half of input
    first_offset = out_offset * 2
    second_offset = first_offset + half_elements

    mask = (out_offset + tl.arange(0, BLOCK)) < half_elements
    first = tl.load(x_ptr + first_offset + tl.arange(0, BLOCK), mask=mask, other=0.0)
    second = tl.load(x_ptr + second_offset + tl.arange(0, BLOCK), mask=mask, other=0.0)

    # ReLU6: clamp to [0, 6]
    first = tl.minimum(tl.maximum(first, 0.0), 6.0)
    second = tl.minimum(tl.maximum(second, 0.0), 6.0)

    # GLU: first * sigmoid(second)
    result = first * tl.sigmoid(second)

    tl.store(out_ptr + out_offset + tl.arange(0, BLOCK), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # GLU splits along last dim, so output last dim is half
        last_dim = shape[-1]
        half_last = last_dim // 2
        out_shape = list(shape[:-1]) + [half_last]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        total_elements = x.numel()
        half_elements = total_elements // 2

        BLOCK = 256
        grid = (triton.cdiv(half_elements, BLOCK),)

        _relu6_glu_kernel[grid](x, out, total_elements, half_elements, BLOCK=BLOCK)

        return out
