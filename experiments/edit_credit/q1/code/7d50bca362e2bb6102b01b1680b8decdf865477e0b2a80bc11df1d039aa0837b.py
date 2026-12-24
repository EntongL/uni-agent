import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    width, out_width,
    IC: tl.constexpr,
    OC: tl.constexpr,
    KS: tl.constexpr,
    W: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    cb = tl.load(conv_bias_ptr + oc)
    b = tl.load(bias_ptr + oc)

    x_base = x_ptr + batch * IC * W

    for o_start in range(0, out_width, BLOCK_OW):
        o_idx = o_start + tl.arange(0, BLOCK_OW)
        mask = o_idx < out_width
        acc = tl.zeros((BLOCK_OW,), dtype=x_ptr.dtype.element_ty)
        for k in tl.range(0, KS):
            # Load x[ic, o_idx + k] for all ic: (IC, BLOCK_OW)
            vals = tl.load(
                x_base + tl.arange(0, IC)[:, None] * W
                + (o_idx + k)[None, :],
                mask=mask[None, :], other=0.0)
            vals = tl.log(1.0 + tl.exp(vals))
            # Load w[oc, ic, k] for all ic: (IC,)
            wk = tl.load(weight_ptr + oc * IC * KS
                         + tl.arange(0, IC) * KS + k)
            acc += tl.sum(vals * wk[:, None], axis=0)
        acc += cb + b
        tl.store(out_ptr + batch * OC * out_width + oc * out_width + o_idx,
                 acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_channels = self.conv1d.out_channels
        kernel_size = self.conv1d.kernel_size[0]
        out_width = width - kernel_size + 1
        out = torch.empty((batch_size, out_channels, out_width),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size, out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            width, out_width,
            IC=in_channels,
            OC=out_channels,
            KS=kernel_size,
            W=width,
            BLOCK_OW=256,
        )
        return out
