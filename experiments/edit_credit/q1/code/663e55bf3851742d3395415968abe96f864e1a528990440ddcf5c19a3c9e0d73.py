import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln(
    x_ptr, out_ptr, w_ptr, b_ptr,
    H, W, H_OUT, W_OUT,
    ptop, pbot,
    eps,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    H_OUT1 = H_OUT * 2
    h = pid // H_OUT1
    n = pid % H_OUT1
    c = h * 2 + n
    hw = tl.arange(0, BLOCK_W)
    hw_mask = hw < W_OUT
    srow = h - ptop
    load_mask = hw_mask & (srow >= 0) & (srow < H)
    base = c * H * W + srow * W + (hw - pbot)
    x = tl.load(x_ptr + base, mask=load_mask, other=0.0)

    mu = tl.sum(x, 0) / W_OUT
    xc = x - mu
    var = tl.sum(xc * xc, 0) / W_OUT
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w_ptr + c)
    bv = tl.load(b_ptr + c)
    y = xc * rstd * wv + bv

    drow = h + ptop + hw
    store_mask = hw_mask & (drow >= 0) & (drow < W_OUT)
    optr = out_ptr + c * H_OUT * W_OUT + drow
    tl.store(optr, y, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.ptop = padding[0]
        self.pbottom = padding[2]
        self.eps = 1e-5

    def forward(self, x):
        N, C, H, W = x.shape
        ptop = self.ptop
        pbottom = self.pbottom
        H_OUT = H + ptop + pbottom
        W_OUT = W + ptop + pbottom
        out = torch.empty((N, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        BLOCK_W = triton.next_power_of_2(W_OUT)
        grid = (N * C * H_OUT,)
        _pad_ln[grid](
            x, out, w, b,
            H, W, H_OUT, W_OUT,
            ptop, pbottom,
            self.eps,
            BLOCK_W=BLOCK_W,
        )
        return out
