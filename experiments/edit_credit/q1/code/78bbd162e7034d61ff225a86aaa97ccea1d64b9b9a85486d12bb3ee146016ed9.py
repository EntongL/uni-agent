import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(X, Y, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, total * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        x_clamped = tl.minimum(tl.maximum(x, 0.0), 6.0)
        y = tl.load(Y + idx, mask=mask)
        out = (x_clamped != 0.0) & y
        tl.store(Out + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu6_logical_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
