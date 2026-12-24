import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr,
    w_ptr,
    wb_ptr,
    bias_ptr,
    out_ptr,
    W, K, Wout,
    BLOCK_W: tl.constexpr,
    C_OUT: tl.constexpr,   # output channels
    C_IN: tl.constexpr,    # input channels
    K_CONST: tl.constexpr,
    P: tl.constexpr,       # padded channel count (power of two >= C_IN)
):
    # flat row index: r = ((n * C_OUT) + c) * Wout + w
    r = tl.program_id(0)
    n = r // (C_OUT * Wout)
    rc = r - n * (C_OUT * Wout)
    c = rc // Wout
    w0 = rc - c * Wout

    offs_w = tl.arange(0, BLOCK_W)
    wpos = w0 + offs_w
    wmask = wpos < Wout

    # padded input-channel index: real channels 0..C_IN-1, then 0 (weight zeroed below)
    offs_p = tl.arange(0, P)
    cin_pad = tl.where(offs_p < C_IN, offs_p, 0)
    in_mask = offs_p < C_IN

    x_base = x_ptr + n * (C_IN * W)
    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for k in tl.static_range(K_CONST):
        # convolution window must stay inside [0, W)
        win_mask = wmask & (wpos + k < W)
        for p in tl.static_range(P):
            cin = cin_pad[p]
            xv = tl.load(x_base + cin * W + wpos + k, mask=win_mask, other=0.0)
            sp = tl.log(1.0 + tl.exp(xv))
            sp = tl.where(win_mask, sp, 0.0)
            wv = tl.load(w_ptr + (c * C_IN + cin) * K + k, mask=in_mask, other=0.0)
            acc += tl.sum(sp * wv)

    wb = tl.load(wb_ptr + c)
    bias = tl.load(bias_ptr + c * Wout + wpos, mask=wmask, other=0.0)
    acc = acc + wb + bias

    obase = out_ptr + r * Wout + wpos
    tl.store(obase, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    @staticmethod
    def _p2(n):
        p = 1
        while p < n:
            p *= 2
            if p >= 4:
                break
        return p

    def forward(self, x):
        B, C_in, W = x.shape
        K = self.kernel_size
        C_out = self.out_channels
        Wout = W - K + 1
        P = self._p2(C_in)
        out = torch.empty((B, C_out, Wout), device=x.device, dtype=x.dtype)
        grid = (B * C_out,)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias,
            out, W, K, Wout,
            BLOCK_W=32, C_OUT=C_out, C_IN=C_in, K_CONST=K, P=P,
        )
        return out.flatten().contiguous()
