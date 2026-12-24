import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mul_kernel(
    x_ptr,          # pointer to input tensor x (flattened)
    w_ptr,          # pointer to scalar weight tensor
    out_ptr,        # pointer to output tensor
    n_elements,     # total number of elements in x
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x_vals = tl.load(x_ptr + offsets, mask=mask)
    # ReLU
    x_relu = tl.maximum(x_vals, tl.zeros_like(x_vals))
    # load scalar weight (broadcast)
    w_val = tl.load(w_ptr)
    y = x_relu * w_val
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        x_2d_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()

        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_mul_kernel[grid](
            x_flat, weight, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x_2d_shape)


def get_inputs():
    batch_size = 128
    input_size = 256
    weight = torch.tensor(2.0)
    return [torch.randn(batch_size, input_size), weight]


def get_init_inputs():
    return []
