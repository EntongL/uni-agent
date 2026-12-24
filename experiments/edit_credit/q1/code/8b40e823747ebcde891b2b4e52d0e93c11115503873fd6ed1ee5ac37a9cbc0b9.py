import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_kernel(
    X,          # [B, inC, W]
    W,          # [outC, inC, k]
    B,          # [outC]
    OUT,        # [B, outC, OW]
    W_sz, OW_sz,
    stride_xb, stride_xc, stride_xw,
    stride_woc, stride_wic, stride_wk,
    stride_ob, stride_oc, stride_ow,
    inC, outC, k, pad, stride,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_oc = tl.program_id(2)

    w_tile = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    oc_tile = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    oc_tile = tl.where(oc_tile < outC, oc_tile, 0)
    w_valid = w_tile < OW_sz

    w_full = w_tile * stride + pad  # [BLOCK_W]

    acc = tl.zeros((BLOCK_W, BLOCK_OC), dtype=tl.float32)
    x_base0 = X + pid_b * stride_xb
    for oc in tl.range(0, BLOCK_OC):
        for ic in tl.range(0, inC):
            for kk in tl.range(0, k):
                wsc = tl.load(W + (pid_oc * BLOCK_OC + oc) * stride_woc
                              + ic * stride_wic
                              + kk * stride_wk)
                pos = w_full + kk * stride_xw
                in_bounds = (pos >= 0) & (pos < W_sz)
                xv = tl.load(x_base0 + ic * stride_xc + pos,
                             mask=in_bounds, other=0.0)
                xv = tl.erf(xv)  # [BLOCK_W]
                acc += xv[:, None] * wsc * (oc_tile == oc)[:, None]  # [BLOCK_W, BLOCK_OC]

    for oc in tl.range(0, BLOCK_OC):
        bsc = tl.load(B + pid_oc * BLOCK_OC + oc)
        acc += bsc * (oc_tile == oc)[:, None]  # [BLOCK_W, BLOCK_OC]

    ob = OUT + pid_b * stride_ob
    tl.store(ob + oc_tile[None, :] * stride_oc + w_tile[:, None] * stride_ow,
             acc, mask=w_valid[:, None] & (oc_tile[None, :] < outC))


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

        BLOCK_OC = 32
        BLOCK_W = 32
        grid = (triton.cdiv(OW, BLOCK_W), B, triton.cdiv(outC, BLOCK_OC))
        _erf_conv1d_kernel[grid](
            x, w, bias, out,
            W, OW,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1), w.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            inC, outC, k, pad, s,
            BLOCK_OC=BLOCK_OC, BLOCK_W=BLOCK_W,
        )
        return out
