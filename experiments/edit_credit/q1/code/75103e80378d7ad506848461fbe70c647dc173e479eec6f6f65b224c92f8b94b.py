import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_maximum_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # reference: relu(x) then maximum(x, 0.0) == relu(x)
        y = tl.maximum(x, 0.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_maximum_kernel[grid](
            x,
            out,
            n_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
