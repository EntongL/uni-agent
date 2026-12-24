import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_two_kernel_impl(
    x_ptr, w1_ptr, w2_ptr, out_ptr,
    n_elements, spatial_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    channel = (offs // spatial_size).to(w1_ptr.dtype.element_ty)
    gamma1 = tl.load(w1_ptr + channel, mask=mask)
    gamma2 = tl.load(w2_ptr + channel, mask=mask)
    # prelu1: max(0, x) + gamma1 * min(0, x)
    y1 = tl.maximum(0, x) + gamma1 * tl.minimum(0, x)
    # prelu2: max(0, y1) + gamma2 * min(0, y1)
    y2 = tl.maximum(0, y1) + gamma2 * tl.minimum(0, y1)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        spatial_size = x.shape[-1] * x.shape[-2] if x.dim() >= 2 else 1
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_two_kernel_impl[grid](
            x, self.prelu1.weight, self.prelu2.weight, out,
            n_elements, spatial_size,
            BLOCK=BLOCK,
        )
        return out
