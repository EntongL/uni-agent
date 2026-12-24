import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, out_channel) slice.
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    # Load weight for this output channel: shape (kernel_size, in_channels)
    # weight layout in Conv1d: (out_channels, in_channels, kernel_size)
    w = tl.load(weight_ptr + oc * in_channels * kernel_size
                + tl.arange(0, in_channels) * kernel_size
                + tl.arange(0, kernel_size)[None, :])
    # w shape: (in_channels, kernel_size)

    cb = tl.load(conv_bias_ptr + oc)

    # Compute softplus of x for this batch: (in_channels, width)
    # x layout: (batch, in_channels, width)
    x_base = x_ptr + batch * in_channels * width
    xs = tl.load(x_base + tl.arange(0, in_channels) * width
                 + tl.arange(0, width)[None, :])
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(xs))
    # sp shape: (in_channels, width)

    # Conv1d with kernel_size, stride=1, padding=0
    # output width = width - kernel_size + 1
    out_width = width - kernel_size + 1
    # For each output position o: sum over ic, k of sp[ic, o+k] * w[ic, k]
    # We process output in blocks of BLOCK_W
    for o_start in range(0, out_width, BLOCK_W):
        o_idx = o_start + tl.arange(0, BLOCK_W)
        mask = o_idx < out_width
        # gather sp[ic, o_idx + k] for all k
        # result: sum over ic and k
        acc = tl.zeros((BLOCK_W,), dtype=sp.dtype)
        for k in tl.range(0, kernel_size):
            # sp[ic, o_idx + k] for all ic: (in_channels, BLOCK_W)
            vals = tl.load(x_base + tl.arange(0, in_channels) * width
                           + (o_idx + k)[None, :],
                           mask=mask[None, :], other=0.0)
            vals = tl.log(1.0 + tl.exp(vals))
            # weight for this k: w[ic, k] -> (in_channels,)
            wk = tl.load(weight_ptr + oc * in_channels * kernel_size
                         + tl.arange(0, in_channels) * kernel_size + k)
            acc += tl.sum(vals * wk[:, None], axis=0)
        acc += cb
        # add bias: bias shape (out_channels, 1)
        b = tl.load(bias_ptr + oc)
        acc += b
        tl.store(out_ptr + (oc * width + o_idx), acc, mask=mask)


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
        out = torch.empty((batch_size, self.out_channels, width),
                          device=x.device, dtype=x.dtype)
        # zero out the padding region (last kernel_size-1 elements)
        # Actually conv1d output width = width - kernel_size + 1
        # but reference returns x + self.bias where x is conv output
        # Conv1d output shape: (batch, out_channels, width - kernel_size + 1)
        # Wait, reference does x = F.conv1d(...) then x = x + self.bias
        # bias_shape = (out_channels, 1), so output is (batch, out_channels, width-kernel_size+1)
        # Let me re-check: the reference returns the conv output + bias
        # Conv1d with padding=0, stride=1: output width = width - kernel_size + 1
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size, self.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=128,
        )
        return out
