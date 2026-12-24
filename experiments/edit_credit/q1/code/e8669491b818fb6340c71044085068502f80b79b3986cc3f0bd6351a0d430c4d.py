import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_sigmoid_kernel(
    x_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    # Detect -inf: x < 0 AND x/2 == x (only -inf satisfies this among negative floats)
    isneginf = (x < 0) & ((x * 0.5) == x)
    # Convert to float: 1.0 where True, 0.0 where False
    val = isneginf.to(tl.float32)

    # sigmoid(val) = 1 / (1 + exp(-val))
    # For val=0: sigmoid(0) = 0.5
    # For val=1: sigmoid(1) = 1/(1+exp(-1))
    result = 1.0 / (1.0 + tl.exp(-val))

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_2d = x.contiguous()
        out = torch.empty_like(x_2d, dtype=torch.float32)
        n_elements = x_2d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isneginf_sigmoid_kernel[grid](x_2d, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
