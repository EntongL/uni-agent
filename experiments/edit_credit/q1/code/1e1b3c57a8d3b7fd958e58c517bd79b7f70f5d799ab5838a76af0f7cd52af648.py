import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    # load full row
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # masked exp for out-of-range
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    softmax = exp / total
    result = tl.cos(softmax)
    tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        # softmax over dim=1 (height), each row has width elements
        height, width = x.shape[1], x.shape[2]
        batch = x.shape[0]
        # reshape to (batch*width, height) so each program handles one row of length height
        # Actually dim=1 means softmax over height axis.
        # Flatten to 2D: (batch * width, height)
        x2d = x.view(batch * width, height)
        out2d = out.view(batch * width, height)
        N = height
        BLOCK = triton.next_power_of_2(N)
        grid = (batch * width,)
        _softmax_cos_kernel[grid](x2d, out2d, N, BLOCK=BLOCK)
        return out
