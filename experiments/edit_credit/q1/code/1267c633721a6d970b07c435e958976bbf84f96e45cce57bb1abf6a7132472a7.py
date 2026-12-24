import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    batch, in_ch, out_ch, width, ksize,
    BLOCK_W: tl.constexpr,
):
    o = tl.program_id(0)
    n = tl.program_id(1)
    w_off = tl.arange(0, BLOCK_W)
    wmask = w_off < width
    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for k in range(ksize):
        t = w_off + (k - (ksize - 1) // 2)
        tmask = wmask & (t >= 0) & (t < width)
        for ic in range(in_ch):
            xv = tl.load(x_ptr + (n * in_ch + ic) * width + t,
                         mask=tmask, other=0.0)
            wv = tl.load(w_ptr + (o * in_ch + ic) * ksize + k)
            acc += xv * wv
    acc += tl.load(bias_ptr + o)
    tl.store(out_ptr + (n * out_ch + o) * width + w_off, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.l1_loss = nn.L1Loss()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight
        x_bias = self.conv.bias
        b, c, w = x.shape
        oc = weight.shape[0]
        ks = weight.shape[2]
        out = torch.empty((b, oc, w), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(w)
        _conv1d_kernel[(oc, b)](
            x, weight, x_bias, out,
            b, c, oc, w, ks,
            BLOCK_W=BLOCK_W,
        )
        out = out + self.bias
        return out
