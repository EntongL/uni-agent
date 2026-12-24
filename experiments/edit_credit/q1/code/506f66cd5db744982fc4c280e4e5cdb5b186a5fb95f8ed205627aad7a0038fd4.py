import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_neg_bias_kernel(
    x_ptr, w_ptr, cb_ptr, b_ptr, out_ptr,
    C, H, W, OC, KH, KW, OH, OW,
    TOTAL,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid, TOTAL, nprog):
        ow = idx % OW
        tmp = idx // OW
        oh = tmp % OH
        n = tmp // OH
        for oc in range(OC):
            s = 0.0
            for kh in range(KH):
                for kw in range(KW):
                    ih = oh + kh
                    iw = ow + kw
                    for c in range(C):
                        wval = tl.load(w_ptr + ((oc * C + c) * KH + kh) * KW + kw)
                        xval = tl.load(x_ptr + (n * C + c) * H * W + ih * W + iw)
                        s += wval * xval
            conv_bias = tl.load(cb_ptr + oc)
            bias = tl.load(b_ptr + oc)
            tl.store(out_ptr + (n * OC + oc) * OH * OW + oh * OW + ow,
                     -(s + conv_bias) + bias)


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
        conv_bias = self.conv.bias
        bias = self.bias
        N, C, H, W = x.shape
        OC = self.out_channels
        KH = KW = self.kernel_size
        OH = H - KH + 1
        OW = W - KW + 1
        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)
        total = N * OH * OW
        grid = (256,)
        _conv2d_neg_bias_kernel[grid](
            x, weight, conv_bias, bias, out,
            C, H, W, OC, KH, KW, OH, OW,
            total,
        )
        return out
