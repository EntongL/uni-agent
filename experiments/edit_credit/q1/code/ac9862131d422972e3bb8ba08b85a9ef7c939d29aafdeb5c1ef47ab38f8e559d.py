import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_sigmoid_min_kernel(
    X, W, CB, BIAS, OUT,
    H, Wd, H_out, W_out,
    stride_bn, stride_bc, stride_bh, stride_bw,
    stride_oc, stride_oi, stride_okh, stride_okw,
):
    # Reference math is fp32 end-to-end; stay in fp32 here (no fp64 casts).
    # Reference: conv -> [N,OC,H,W]; +bias; sigmoid; min over OC(dim1) -> [N,H,W].
    # OUT[b,h,w] = min over oc of sigmoid(conv[b,oc,h,w]).
    pid_bh = tl.program_id(0)
    b = pid_bh // H_out
    h = pid_bh % H_out

    # W_out == 32 for this task; power-of-two arange, single store.
    w = tl.arange(0, 32)          # [W]
    wmask = w < W_out

    # 27 im2col taps: idx = ic*9 + kh*3 + kw  (KH=KW=3, IC=3)
    idx = tl.arange(0, 27)
    ic = idx // 9
    rem = idx % 9
    kh = rem // 3
    kw = rem % 3

    # input coords for fixed (b,h): ih depends on kh; iw depends on w,kw
    ih = h + (kh - 1)                                  # [27]
    iw = w[:, None] + (kw - 1)[None, :]                # [W, 27]

    mask_in = (iw >= 0) & (iw < Wd) & (ih[None, :] >= 0) & (ih[None, :] < H)  # [W,27]

    # X[b, ic, ih, iw] -> [W, 27]
    x_ptr = X + b * stride_bn + ic[None, :] * stride_bc + ih[None, :] * stride_bh + iw * stride_bw
    x_val = tl.load(x_ptr, mask=mask_in, other=0.0)    # [W, 27] fp32

    # W[oc, ic, kh, kw] -> load [16, 27]; transpose -> [27, 16]
    oc_idx = tl.arange(0, 16)
    w_ptr = W + oc_idx[:, None] * stride_oc + ic[None, :] * stride_oi \
        + kh[None, :] * stride_okh + kw[None, :] * stride_okw
    w_val_t = tl.trans(tl.load(w_ptr))                 # [27, 16] fp32

    # conv pre-activation [W, 16] = sum_t x[W,t] * Wt[t,oc], fp32.
    prod = x_val[:, :, None] * w_val_t[None, :, :]     # [W, 27, 16] fp32
    dot = tl.sum(prod, axis=1)                          # [W, 16] fp32

    cb_val = tl.load(CB + oc_idx)      # [16] fp32
    bias_val = tl.load(BIAS + oc_idx)  # [16] fp32
    pre = dot + (cb_val + bias_val)[None, :]           # [W, 16] fp32
    sig = tl.sigmoid(pre)                            # [W, 16] fp32

    # min over oc (axis=1) -> [W]
    m = tl.min(sig, axis=1)                          # [W]

    out_ptr = OUT + b * (H_out * W_out) + h * W_out + w
    tl.store(out_ptr, m, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self.conv.out_channels
        H_out = H
        W_out = Wd

        x = x.contiguous()
        wt = self.conv.weight.contiguous()  # [OC, IC, KH, KW]
        cb = self.conv.bias.detach().contiguous() if self.conv.bias is not None else torch.zeros(OC, device=x.device, dtype=x.dtype)
        bias_flat = self.bias.reshape(OC).contiguous()

        out = torch.empty((N, H_out, W_out), device=x.device, dtype=x.dtype)

        swb = x.stride()
        swt = wt.stride()

        grid = (N * H_out,)
        _conv_sigmoid_min_kernel[grid](
            x, wt, cb, bias_flat, out,
            H, Wd, H_out, W_out,
            swb[0], swb[1], swb[2], swb[3],
            swt[0], swt[1], swt[2], swt[3],
        )
        return out
