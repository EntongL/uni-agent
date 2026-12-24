import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        device = x.device

        # Step 1: Compute tanh in Triton
        tanh_out = torch.empty_like(x)
        BLOCK_TANH = 4096
        grid_tanh = (triton.cdiv(n_elements, BLOCK_TANH),)
        _tanh_kernel[grid_tanh](x, tanh_out, n_elements, BLOCK=BLOCK_TANH, num_warps=8)

        # Step 2: Compute median using torch (reduction over 393216 elements)
        result = torch.median(tanh_out)
        return result
