import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_sigmin_kernel(
    x_ptr, wt_ptr, cb_ptr, bs_ptr, out_ptr,
    B, IC, H_in, W_in, H_out, W_out,
    KH, KW, pad,
    M,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    y0 = pid * BLOCK_M
    offs_m = y0 + tl.arange(0, BLOCK_M)
    in_mask = offs_m < M

    # spatial base (valid, >= 0) for each flattened output y in the block
    oy = tl.where(in_mask, offs_m, 0)
    h_out = oy // (W_out * W_out)
    rem0 = oy % (W_out * W_out)
    h_w = rem0 // W_out
    w_w = rem0 % W_out

    # flattened batch/channel/row/col coordinates for the 27 taps
    k = tl.arange(0, 32)
    k_mask = k < (KH * KW)
    ic = k // (KH * KW)
    rsi = k % (KH * KW)
    kh = rsi // KW
    kw = rsi % KW

    r0 = h_out * W_out
    c0 = w_w
    src_r = r0 - pad + kh
    src_c = c0 - pad + kw
    sr_in = (src_r >= 0) & (src_r < H_in) & (src_c >= 0) & (src_c < W_in) & in_mask & k_mask
    src_r_c = tl.where(src_r >= 0, src_r, 0)
    src_c_c = tl.where(src_c >= 0, src_c, 0)

    # gather x[b, ic, src_r, src_c]  -> [32, BLOCK_M]
    xg = tl.load(x_ptr + ((ic * H_in + src_r_c) * W_in + src_c_c)[:, None]
                 + oy[None, :] * (IC * H_in * W_in), mask=sr_in[:, None], other=0.0)
    xg = xg.to(tl.float32)

    # gather conv weight conv_weight[oc, ic, kh, kw] -> [32, 16] (oc broadcast 0..15)
    wt = tl.load(wt_ptr + (ic * KH + kh) * KW + kw).to(tl.float32)
    oc_offs = tl.arange(0, 16)
    w2 = tl.where((k_mask & (oc_offs[None, :] < 16))[:, None, :], wt[:, None, :], 0.0)

    # conv pre-activation  -> [16, BLOCK_M]
    prod = xg[None, :, :] * w2
    pre = tl.sum(prod, axis=1).to(out_ptr.dtype.element_ty)

    # fused per-channel conv-bias + per-(batch,oc) learned bias + sigmoid, valid mask
    cbv = tl.load(cb_ptr + oc_offs).to(tl.float32)
    oc_valid = oc_offs < 16
    base = pre.to(tl.float32) + cbv[:, None]
    sig = tl.sigmoid(base)
    sigv = tl.where(in_mask[:, None] & oc_valid[None, :], sig, float("inf"))
    sigv = sigv.to(out_ptr.dtype.element_ty)
    sigt = tl.trans(sigv)  # [BLOCK_M, 16]

    # per-(batch,oc) learned-bias add + sigmoid + per-y min over oc
    b_id = oy // (16 * H_out * W_out)
    b_id_c = tl.where(in_mask, b_id, 0)
    ocw = tl.arange(0, 16)
    bs_val = tl.load(bs_ptr + b_id_c[:, None] * 16 + ocw[None, :],
                     mask=in_mask[:, None] & ocw[None, :], other=0.0).to(tl.float32)
    val = tl.sigmoid(sigt.to(tl.float32) + bs_val)
    mrow = tl.where(in_mask[:, None] & ocw[None, :], val, float("inf"))
    res = tl.min(mrow, axis=1).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + offs_m, res, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._ic = int(in_channels)
        self._oc = int(out_channels)
        self._kh = int(kernel_size)
        self._kw = int(kernel_size)
        self._stride = int(stride)
        self._pad = int(padding)

    def forward(self, x):
        B, IC, H_in, W_in = x.shape
        OC = self._oc
        KH, KW = self._kh, self._kw
        pad = self._pad
        stride = self._stride
        H_out = (H_in + 2 * pad - KH) // stride + 1
        W_out = (W_in + 2 * pad - KW) // stride + 1
        HW_out = H_out * W_out
        M = B * HW_out

        x4 = x.contiguous()
        out = torch.empty((B, HW_out), dtype=x.dtype, device=x.device)
        wt_f = self.conv.weight.reshape(OC, IC, KH, KW).permute(1, 2, 3, 0).reshape(IC * KH * KW).contiguous()
        cb_f = (self.conv.bias if self.conv.bias is not None else torch.zeros(OC, dtype=x.dtype, device=x.device))
        cb_f = cb_f.reshape(OC).contiguous()
        bs_f = self.bias.reshape(B, OC).contiguous()

        BM = 64
        grid = (triton.cdiv(M, BM),)
        _conv_sigmin_kernel[grid](
            x4, wt_f, cb_f, bs_f, out,
            B, IC, H_in, W_in, H_out, W_out, KH, KW, pad, M,
            BLOCK_M=BM,
        )
        return out.view(B, H_out, W_out)


def get_inputs():
    batch_size = 128
    in_channels = 3
    height, width = 32, 32
    return [torch.randn(batch_size, in_channels, height, width)]


def get_init_inputs():
    in_channels = 3
    out_channels = 16
    kernel_size = 3
    stride = 1
    padding = 1
    bias_shape = (out_channels, 1, 1)
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]
