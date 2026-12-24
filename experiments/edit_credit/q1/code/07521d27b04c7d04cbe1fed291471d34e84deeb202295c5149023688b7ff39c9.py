import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # relu: max(x, 0)
        y = tl.maximum(x, 0.0)
        # maximum with 0.0: max(y, 0) -> same as y
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_maximum_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
