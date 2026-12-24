import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_neg_bias_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OC, KH, KW,
):
    pid = tl.program_id(0)
    # each program handles one (n, oh, ow) output location
    ow = pid % W
    tmp = pid // W
    oh = tmp % H
    n = tmp // H

    for oc in range(OC):
        s = tl.zeros((1,), dtype=tl.float32)
        for kh in range(KH):
            for kw in range(KW):
                ih = oh + kh
                iw = ow + kw
                for c in range(C):
                    wval = tl.load(w_ptr + ((oc * C + c) * KH + kh) * KW + kw)
                    xval = tl.load(x_ptr + (n * C + c) * H * W + ih * W + iw)
                    s += wval * xval
        bias = tl.load(b_ptr + oc)
        tl.store(out_ptr + (n * OC + oc) * H * W + oh * W + ow, -s + bias)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        weight = self.conv.weight
        bias = self.bias
        N, C, H, W = x.shape
        OC = self.out_channels
        KH = KW = self.kernel_size
        out = torch.empty((N, OC, H, W), device=x.device, dtype=x.dtype)
        grid = (N * H * W,)
        _conv2d_neg_bias_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, OC, KH, KW,
        )
        return out
