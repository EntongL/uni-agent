import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
    IC: tl.constexpr,
    KS: tl.constexpr,
):
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    # Load weight for this output channel: (IC, KS)
    # weight layout: (out_channels, in_channels, kernel_size)
    w = tl.load(weight_ptr + oc * IC * KS
                + tl.arange(0, IC) * KS
                + tl.arange(0, KS)[None, :])
    # w shape: (IC, KS)

    cb = tl.load(conv_bias_ptr + oc)
    b = tl.load(bias_ptr + oc)

    x_base = x_ptr + batch * in_channels * width
    out_width = width - kernel_size + 1

    for o_start in range(0, out_width, BLOCK_W):
        o_idx = o_start + tl.arange(0, BLOCK_W)
        mask = o_idx < out_width
        acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
        for k in tl.range(0, KS):
            vals = tl.load(x_base + tl.arange(0, IC) * width
                           + (o_idx + k)[None, :],
                           mask=mask[None, :], other=0.0)
            vals = tl.log(1.0 + tl.exp(vals))
            wk = tl.load(weight_ptr + oc * IC * KS
                         + tl.arange(0, IC) * KS + k)
            acc += tl.sum(vals * wk[:, None], axis=0)
        acc += cb + b
        tl.store(out_ptr + (oc * out_width + o_idx), acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_weight = torch.randn(out_channels, in_channels, kernel_size)
        self.conv_bias = torch.randn(out_channels)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size, self.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=128,
            IC=self.in_channels,
            KS=self.kernel_size,
        )
        return out
