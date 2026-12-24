import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_neg_kernel(
    X_ptr,            # (N, IC, H, W) contiguous
    WT_ptr,           # (OC, IC*K*K) contiguous, WT[oc, ic*K*K + k] = W[oc, ic, k]
    B_ptr,            # (OC,)
    OUT_ptr,          # (N, OC, OH, OW) contiguous, result = -convT(x)
    N, IC, H, W, OC, K,
    OH, OW,
    stride_xn, stride_xc, stride_xh, stride_xw,
    stride_on, stride_oc, stride_oh, stride_ow,
    K2: tl.constexpr,
):
    # program (pid_m, pid_n):  pid_m = n*OC*OH + oc*OH + oh ; pid_n = ow
    pid_m = tl.program_id(0)
    ow = tl.program_id(1)

    oh = pid_m % OH
    tmp = pid_m // OH
    oc = tmp % OC
    n = tmp // OC

    xbase = X_ptr + n * stride_xn
    k2base = WT_ptr + oc * K2

    acc = 0.0
    for ic in tl.range(0, IC):
        xic = xbase + ic * stride_xc
        for kh in tl.range(0, K):
            iw = (ow + 1) * 2 - kh - 1
            for kw in tl.range(0, K):
                ih = (oh + 1) * 2 - kw - 1
                in_ok = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                xval = tl.load(xic + ih * stride_xh + iw * stride_xw,
                               mask=in_ok, other=0.0)
                wval = tl.load(k2base + ic * K2 + kh * K + kw)
                acc += xval * wval

    bias_val = tl.load(B_ptr + oc)
    out_val = -(bias_val + acc)

    out_addr = OUT_ptr + n * stride_on + oc * stride_oc \
        + oh * stride_oh + ow * stride_ow
    tl.store(out_addr, out_val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        N, IC, H, W = x.shape
        OC = self.conv_transpose.out_channels
        K = self.conv_transpose.kernel_size
        if isinstance(K, (tuple, list)):
            K = K[0]
        s = self.conv_transpose.stride
        if isinstance(s, (tuple, list)):
            s = s[0]
        p = self.conv_transpose.padding
        if isinstance(p, (tuple, list)):
            p = p[0]
        op = self.conv_transpose.output_padding
        if isinstance(op, (tuple, list)):
            op = op[0]

        OH = (H - 1) * s - 2 * p + K + op
        OW = (W - 1) * s - 2 * p + K + op

        x = x.contiguous()
        W = self.conv_transpose.weight.data.contiguous()   # (OC, IC, K, K)
        WT = W.reshape(OC, IC * K * K).contiguous()        # (OC, IC*K*K)
        b = self.conv_transpose.bias.contiguous()

        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)

        def grid(meta):
            return (N * OC * OH, OW)

        _conv_transpose_neg_kernel[grid](
            x, WT, b, out,
            N, IC, H, W, OC, K, OH, OW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            K2=IC * K * K,
        )
        return out
