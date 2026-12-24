import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(X, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        y = tl.maximum(x, 0.0)
        y = tl.maximum(y, 0.0)
        tl.store(Y + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_kernel[grid](x, y, n_elements, BLOCK=BLOCK)
        return y
