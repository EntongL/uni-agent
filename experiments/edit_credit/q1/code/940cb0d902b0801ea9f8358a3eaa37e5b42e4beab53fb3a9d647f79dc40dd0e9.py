import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_pad_ln(
    x_ptr, out_ptr, w_ptr, b_ptr,
    N, C, H, W, H_OUT, W_OUT,
    ptl, ptr, pbr, pbl,
    eps,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // H_OUT
    ho = pid % H_OUT
    c = tl.arange(0, BLOCK_C)
    r = tl.arange(0, BLOCK_W)
    cmask = c < C

    # 2D tile: rows = W_OUT (r), cols = C (c). x[n, c, h, r] contiguous in r.
    src_r = ho - pbl
    mrow = (src_r >= 0) & (src_r < H)
    mc = c < C
    load_mask = mrow[:, None] & mc[None, :]
    xptr = x_ptr + n * C * H * W + c[None, :] * H * W + src_r * W + r[:, None]
    xtile = tl.load(xptr, mask=load_mask, other=0.0)

    mu = tl.sum(xtile, 0) / C
    xc = xtile - mu
    var = tl.sum(xc * xc, 0) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w_ptr + c, mask=mc, other=0.0)
    bv = tl.load(b_ptr + c, mask=mc, other=0.0)
    ytile = xc * rstd * wv + bv

    dst_r = ho + pbr + r
    dst_mask = (dst_r >= 0) & (dst_r < W_OUT)
    omc = c < C
    store_mask = dst_mask[:, None] & omc[None, :]
    optr = out_ptr + n * C * H_OUT * W_OUT + c[None, :] * H_OUT * W_OUT + dst_r[:, None]
    tl.store(optr, ytile, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.ptl = padding[0]
        self.ptr = padding[1]
        self.pbr = padding[2]
        self.pbl = padding[3]
        self.eps = 1e-5

    def forward(self, x):
        N, C, H, W = x.shape
        ptl, ptr, pbr, pbl = self.ptl, self.ptr, self.pbr, self.pbl
        H_OUT = H + pbl + pbr
        W_OUT = W + ptl + ptr
        out = torch.empty((N, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        BLOCK_C = max(16, triton.next_power_of_2(C))
        BLOCK_W = triton.next_power_of_2(W_OUT)
        grid = (N * H_OUT,)
        _fused_pad_ln[grid](
            x, out, w, b,
            N, C, H, W, H_OUT, W_OUT,
            ptl, ptr, pbr, pbl,
            self.eps,
            BLOCK_C=BLOCK_C,
            BLOCK_W=BLOCK_W,
        )
        return out
