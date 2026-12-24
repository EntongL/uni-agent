import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_min_kernel(X1, X2, Out, N, min_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, N, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        a = tl.load(X1 + offs, mask=mask)
        b = tl.load(X2 + offs, mask=mask)
        y = a - b
        y = tl.maximum(y, min_value)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, min_value):
        super().__init__()
        self.min_value = min_value

    def forward(self, x_tensor_1, x_tensor_2):
        out = torch.empty_like(x_tensor_1)
        n = x_tensor_1.numel()
        BLOCK = 1024
        grid = (256,)
        _sub_clamp_min_kernel[grid](
            x_tensor_1, x_tensor_2, out, n, self.min_value, BLOCK=BLOCK
        )
        return out
