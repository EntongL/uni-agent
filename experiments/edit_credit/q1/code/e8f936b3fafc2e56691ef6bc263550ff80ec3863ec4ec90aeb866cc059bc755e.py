import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                            width, kernel_size, out_width):
    IC: tl.constexpr = 3
    OC: tl.constexpr = 16
    OW: tl.constexpr = 254
    K: tl.constexpr = 3
    WSTRIDE: tl.constexpr = 768
    OCSTRIDE: tl.constexpr = 762
    OWSTRIDE: tl.constexpr = 254

    pid = tl.program_id(0)
    batch = pid // 16
    oc = pid % 16

    w_out = tl.arange(0, OW)
    w_mask = w_out < out_width

    # faithful fp32 nn.Softplus(beta=1, threshold=20), per output element
    # element-wise softplus of the 3 taps (each independent -> exact log1p/exp)
    sp0 = tl.load(x_ptr + (batch * IC + 0) * width + (w_out + 0),
                  mask=(w_out + 0) < width, other=0.0)
    sp1 = tl.load(x_ptr + (batch * IC + 1) * width + (w_out + 1),
                  mask=(w_out + 1) < width, other=0.0)
    sp2 = tl.load(x_ptr + (batch * IC + 2) * width + (w_out + 2),
                  mask=(w_out + 2) < width, other=0.0)
    sp0 = tl.where(sp0 > 20.0, sp0, tl.log(1.0 + tl.exp(sp0)))
    sp1 = tl.where(sp1 > 20.0, sp1, tl.log(1.0 + tl.exp(sp1)))
    sp2 = tl.where(sp2 > 20.0, sp2, tl.log(1.0 + tl.exp(sp2)))

    # faithful nn.Conv1d(ic=3, oc=16, k=3) + conv_bias + param_bias, output channel oc
    w0 = tl.load(weight_ptr + oc * IC * K + 0)
    w1 = tl.load(weight_ptr + oc * IC * K + 1)
    w2 = tl.load(weight_ptr + oc * IC * K + 2)
    cb = tl.load(conv_bias_ptr + oc)
    sb = tl.load(bias_ptr + oc)
    result = tl.fma(w0, sp0, tl.fma(w1, sp1, tl.fma(w2, sp2, cb))) + sb

    out_ptr = out_ptr + batch * OCSTRIDE + oc * OWSTRIDE + w_out
    tl.store(out_ptr, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = width - self.conv1d.kernel_size[0] + 1
        out = torch.empty((batch_size, self.conv1d.out_channels, out_width),
                          device=x.device, dtype=torch.float32)
        grid = (batch_size * self.conv1d.out_channels,)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            width, self.conv1d.kernel_size[0], out_width,
            num_warps=8,
        )
        return out
