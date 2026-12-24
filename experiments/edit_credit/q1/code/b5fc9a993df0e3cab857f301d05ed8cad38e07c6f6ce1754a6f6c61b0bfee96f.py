import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    in_ptr,
    out_ptr,
    R,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    base = in_ptr + row * C
    col = tl.arange(0, BLOCK_C)
    mask = col < C

    x = tl.load(base + col, mask=mask, other=float("-inf")).to(tl.float32)
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(out_ptr + row * C + col, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        x = x.contiguous()
        out = torch.empty_like(x)

        if x.dim() == 2:
            R, C = x.shape
            if dim == 0:
                R, C = C, R
                src, dst = x, out
            else:
                src, dst = x, out
        else:
            raise ValueError("expected 2D input")

        BLOCK_C = triton.next_power_of_2(max(1, C))
        _softmax_kernel[(R,)](src, dst, R, C, BLOCK_C=BLOCK_C)
        return out
