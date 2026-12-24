import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_kernel(
    X,          # [B, inC, W]
    W,          # [outC, inC, k]
    BIAS,       # [outC]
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

        w_full = ow * stride + pad
        base_x = X + b * stride_xb
        acc = 0.0
        for ic in tl.range(0, inC):
            for kk in tl.range(0, k):
                wsc = tl.load(W + oc * stride_woc + ic * stride_wic + kk * stride_wk)
                pos = w_full + kk * stride_xw
                in_bounds = (pos >= 0) & (pos < W_sz)
                xv = tl.load(base_x + ic * stride_xc + pos, mask=in_bounds, other=0.0)
                xv = tl.erf(xv)
                acc += xv * wsc
        acc += tl.load(BIAS + oc)
        tl.store(OUT + b * stride_ob + oc * stride_oc + ow * stride_ow, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # Conv1d weight layout: [outC, inC, k]; bias: [outC]
        self.w = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        # Deterministic weight init mirroring nn.Conv1d kaiming_uniform_(a=sqrt(5)).
        self._init_weights()

    def _init_weights(self):
        inC = self.in_channels
        k = self.kernel_size
        std = (1.0 / (inC * k * k)) ** 0.5
        bound = (6.0 ** 0.5) * std
        self.w.data = (torch.rand(self.w.shape) * 2.0 - 1.0) * bound

    def forward(self, x):
        B, inC, W = x.shape
        outC, k, s, pad = self.out_channels, self.kernel_size, self.stride, self.padding
        OW = (W + 2 * pad - k) // s + 1
        x = x.contiguous()
        w = self.w.contiguous()
        bias = self.bias.reshape(outC).contiguous()
        out = torch.empty((B, outC, OW), device=x.device, dtype=x.dtype)

        NUM_P = 256
        _erf_conv1d_kernel[(NUM_P,)](
            x, w, bias, out,
            B, W, OW,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1), w.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            inC, outC, k, pad, s,
            NUM_P=NUM_P,
        )
        return out
