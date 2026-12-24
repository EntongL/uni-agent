import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_kernel(
    X,          # [B, inC, W]
    W,          # [outC, inC, k]  (conv1d.weight)
    CB,         # [outC]          (conv1d.bias, inner conv bias)
    TB,         # [outC]          (top-level self.bias, reshaped to [outC])
    OUT,        # [B, outC, OW]
    Bb, W_sz, OW_sz,
    stride_xb, stride_xc, stride_xw,
    stride_woc, stride_wic, stride_wk,
    stride_ob, stride_oc, stride_ow,
    inC, outC, k, pad, stride,
    NUM_P: tl.constexpr,
):
    pid = tl.program_id(0)
    stride_p = tl.num_programs(0)

    total = Bb * outC * OW_sz
    for idx in tl.range(pid, total, stride_p):
        ow = idx % OW_sz
        tmp = idx // OW_sz
        oc = tmp % outC
        b = tmp // outC

        # nn.Conv1d input index for output ow: pos = ow*stride - pad + kk
        base_in = ow * stride - pad
        base_x = X + b * stride_xb
        # accumulate in float64 to avoid float32 re-ordering noise vs torch
        acc = tl.zeros((), dtype=tl.float64)
        for ic in tl.range(0, inC):
            for kk in tl.range(0, k):
                wsc = tl.load(W + oc * stride_woc + ic * stride_wic + kk * stride_wk).to(tl.float64)
                pos = base_in + kk * stride_xw
                in_bounds = (pos >= 0) & (pos < W_sz)
                xv = tl.load(base_x + ic * stride_xc + pos, mask=in_bounds, other=0.0)
                xv = tl.erf(xv).to(tl.float64)
                acc += xv * wsc
        acc += tl.load(CB + oc).to(tl.float64)
        acc += tl.load(TB + oc).to(tl.float64)
        tl.store(OUT + b * stride_ob + oc * stride_oc + ow * stride_ow, acc.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        # Mirror the reference parameter names/shapes so the evaluator's
        # weight sync (reference -> candidate) matches key-by-key.
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, inC, W = x.shape
        outC = self.conv1d.out_channels
        k = self.conv1d.kernel_size[0]
        s = self.conv1d.stride[0]
        pad = self.conv1d.padding[0]
        OW = (W + 2 * pad - k) // s + 1

        x = x.contiguous()
        w = self.conv1d.weight.contiguous()
        cb = self.conv1d.bias.reshape(outC).contiguous()
        tb = self.bias.reshape(outC).contiguous()
        out = torch.empty((B, outC, OW), device=x.device, dtype=x.dtype)

        NUM_P = 256
        _erf_conv1d_kernel[(NUM_P,)](
            x, w, cb, tb, out,
            B, W, OW,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1), w.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            inC, outC, k, pad, s,
            NUM_P=NUM_P,
        )
        return out
