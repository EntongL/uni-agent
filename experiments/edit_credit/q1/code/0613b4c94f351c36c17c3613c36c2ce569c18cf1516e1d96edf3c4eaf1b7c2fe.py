import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Out, N0, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row_in_out = pid  # output row index
    src_row = (N0 - 1) - row_in_out  # flip on dim 0
    offs = tl.arange(0, BLOCK_SIZE)
    in_mask = offs < HW
    base = X + src_row * HW
    val = tl.load(base + offs, mask=in_mask)
    sig = tl.sigmoid(val)
    obase = Out + row_in_out * HW
    tl.store(obase + offs, sig, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        # Flip on dim 0; flatten remaining dims
        if ndim == 1:
            N0 = x.shape[0]
            HW = 1
        else:
            N0 = x.shape[0]
            HW = 1
            for d in shape[1:]:
                HW *= d
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(1, HW))
        _flip_sigmoid_kernel[(N0,)](x, out, N0, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
