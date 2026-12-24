import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, conv_bias_ptr, out_ptr,
    batch, in_ch, out_ch, in_w, out_w, ksize,
    BLOCK_W: tl.constexpr, BLOCK_IC: tl.constexpr,
):
    o = tl.program_id(0)
    n = tl.program_id(1)
    w_off = tl.arange(0, BLOCK_W)
    wmask = w_off < out_w
    ic_off = tl.arange(0, BLOCK_IC)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(ksize):
        t = w_off + k
        tmask = wmask & (t < in_w)
        xv = tl.load(
            x_ptr + (n * in_ch + ic_off[:, None]) * in_w + t[None, :],
            mask=tmask[None, :], other=0.0,
        ).to(tl.float32)
        wv = tl.load(w_ptr + (o * in_ch + ic_off) * ksize + k).to(tl.float32)
        acc += tl.sum(xv * wv[:, None], axis=0)
    cb = tl.load(conv_bias_ptr + o).to(tl.float32)
    acc += cb
    tl.store(out_ptr + (n * out_ch + o) * out_w + w_off,
             acc.to(out_ptr.dtype.element_ty), mask=wmask)


@triton.jit
def _add_bias_kernel(
    conv_out_ptr, bias_ptr, out_ptr,
    out_ch, out_w,
    BLOCK_W: tl.constexpr,
):
    o = tl.program_id(0)
    n = tl.program_id(1)
    w_off = tl.arange(0, BLOCK_W)
    wmask = w_off < out_w
    base = (n * out_ch + o) * out_w + w_off
    v = tl.load(conv_out_ptr + base, mask=wmask, other=0.0)
    b = tl.load(bias_ptr + o)
    tl.store(out_ptr + base, (v + b), mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.l1_loss = nn.L1Loss()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight
        conv_bias = self.conv.bias
        b, c, w = x.shape
        oc = weight.shape[0]
        ks = weight.shape[2]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        out_w = (w + 2 * padding - dilation * (ks - 1) - 1) // stride + 1
        BLOCK_W = triton.next_power_of_2(out_w)
        BLOCK_IC = triton.next_power_of_2(c)
        conv_out = torch.empty((b, oc, out_w), device=x.device, dtype=x.dtype)
        _conv1d_kernel[(oc, b)](
            x, weight, conv_bias, conv_out,
            b, c, oc, w, out_w, ks,
            BLOCK_W=BLOCK_W, BLOCK_IC=BLOCK_IC,
        )
        out = torch.empty((b, oc, out_w), device=x.device, dtype=x.dtype)
        _add_bias_kernel[(oc, b)](
            conv_out, self.bias, out,
            oc, out_w,
            BLOCK_W=BLOCK_W,
        )
        return out
