import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_addcmul_kernel(x_ptr, w_ptr, b_ptr, out_ptr, n_elements, spatial, value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for base in range(pid * BLOCK, n_elements, stride):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        spatial_idx = offs % spatial
        w = tl.load(w_ptr + spatial_idx, mask=mask)
        b = tl.load(b_ptr + spatial_idx, mask=mask)
        x = tl.maximum(x, 0.0)
        result = x + value * (w * b)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, weight_shape, bias_shape, value):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.value = value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        spatial = self.weight.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_addcmul_kernel[grid](
            x, self.weight, self.bias, out, n_elements, spatial, self.value,
            BLOCK=BLOCK,
        )
        return out
