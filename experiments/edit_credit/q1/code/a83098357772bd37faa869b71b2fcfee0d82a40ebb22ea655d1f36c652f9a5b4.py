import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, divisor, channels,
                     batch, hw, in_c, BLOCK: tl.constexpr):
    n = batch * channels * hw
    total = tl.num_programs(0)
    p = tl.program_id(0)
    for i in range(p * BLOCK, n, total * BLOCK):
        idx = i
        b = idx // (channels * hw)
        rem = idx % (channels * hw)
        c = rem // hw
        hw_idx = rem % hw
        if c < in_c:
            v = tl.load(x_ptr + (b * in_c + c) * hw + hw_idx) / divisor
        elif c < in_c + (channels - in_c):
            v = tl.load(t1_ptr + (c - in_c))
        else:
            v = tl.load(t2_ptr + (c - in_c - (channels - in_c)))
        tl.store(out_ptr + idx, v)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch = x.shape[0]
        in_c = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        channels = self.channels
        out = torch.empty((batch, channels, x.shape[2], x.shape[3]),
                          dtype=x.dtype, device=x.device)
        grid = (256,)
        _div_cat_kernel[grid](x, self.tensor1, self.tensor2, out,
                              self.divisor, channels, batch, hw, in_c,
                              BLOCK=128, num_warps=8)
        return out
