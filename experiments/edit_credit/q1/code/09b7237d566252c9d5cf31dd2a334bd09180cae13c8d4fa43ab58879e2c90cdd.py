import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_sigmoid_min_kernel(
    X, W, BIAS, OUT,
    N, C, H, Wd, OC, KH, KW,
    stride_bn, stride_bc, stride_bh, stride_bw,
    stride_oc, stride_oi, stride_okh, stride_okw,
    H_out, W_out,
):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    b = pid_bh // H_out
    h = pid_bh % H_out
    w = pid_w

    # spatial source base
    h0 = h  # since stride 1, output h maps to input h + (kh-1)
    w0 = w

    # Build the 27-dim im2col index: idx = ic*9 + kh*3 + kw  (KH=KW=3)
    # We handle general KH/KW=3 but keep constants.
    idx = tl.arange(0, 27)
    ic = idx // 9
    rem = idx % 9
    kh = rem // 3
    kw = rem % 3

    # input coords
    ih = h0 + (kh - 1)
    iw = w0 + (kw - 1)

    mask_in = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)

    # X pointer: X[b, ic, ih, iw]
    x_ptr = X + b * stride_bn + ic * stride_bc + ih * stride_bh + iw * stride_bw
    x_val = tl.load(x_ptr, mask=mask_in, other=0.0)  # [27]

    # oc axis
    oc_idx = tl.arange(0, 16)
    # W tile: [16, 27]  W[oc, ic, kh, kw]
    # element addr for oc,ic,kh,kw
    w_ptr = W + oc_idx[:, None] * stride_oc + ic[None, :] * stride_oi \
        + kh[None, :] * stride_okh + kw[None, :] * stride_okw
    w_val = tl.load(w_ptr)  # [16, 27]

    # conv sum over 27
    acc = tl.sum(w_val * x_val[None, :], axis=1)  # [16]

    # bias [16]
    bias_val = tl.load(BIAS + oc_idx)  # [16]
    acc = acc + bias_val

    # sigmoid
    sig = tl.sigmoid(acc)  # [16]

    # min over oc
    m = tl.min(sig, axis=0)  # scalar

    # store OUT[b, h, w]
    out_ptr = OUT + b * (H_out * W_out) + h * W_out + w
    tl.store(out_ptr, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self.conv.out_channels
        IC = self.conv.in_channels
        KH = self.conv.kernel_size[0]
        KW = self.conv.kernel_size[1]
        H_out = H  # stride1 pad1 k3
        W_out = Wd

        x = x.contiguous()
        wt = self.conv.weight.contiguous()  # [OC, IC, KH, KW]
        bias_t = self.bias.contiguous()  # [OC,1,1] -> flatten [OC]
        bias_flat = bias_t.reshape(OC)

        out = torch.empty((N, H_out, W_out), device=x.device, dtype=x.dtype)

        swb = x.stride()
        swt = wt.stride()

        def grid(meta):
            return (N * H_out, W_out)

        _conv_sigmoid_min_kernel[grid](
            x, wt, bias_flat, out,
            N, C, H, Wd, OC, KH, KW,
            swb[0], swb[1], swb[2], swb[3],
            swt[0], swt[1], swt[2], swt[3],
            H_out, W_out,
        )
        return out
