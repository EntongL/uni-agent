import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels,
    width, kernel_size, stride, padding, dilation,
    BLOCK_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # Each program handles one (batch, out_channel) row.
    pid = tl.program_id(0)
    oc = pid % out_channels
    b = pid // out_channels

    in_per_out = in_channels // out_channels
    in_start = oc * in_per_out

    out_len = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    for out_start in range(0, out_len, BLOCK_W):
        offs = out_start + tl.arange(0, BLOCK_W)
        mask = offs < out_len

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in range(kernel_size):
            # input index for output position o: o*stride - padding + k*dilation
            in_idx = offs * stride - padding + k * dilation
            in_mask = mask & (in_idx >= 0) & (in_idx < width)
            for ic in range(in_per_out):
                x_val = tl.load(x_ptr + b * in_channels * width + (in_start + ic) * width + in_idx,
                                mask=in_mask, other=0.0)
                w_val = tl.load(w_ptr + oc * in_channels * kernel_size + (in_start + ic) * kernel_size + k)
                acc += x_val * w_val

        if HAS_BIAS:
            acc += tl.load(b_ptr + oc)

        # round to nearest even (torch.round semantics)
        out_val = tl.where(acc >= 0, tl.floor(acc + 0.5), tl.ceil(acc - 0.5))
        tl.store(out_ptr + b * out_channels * out_len + oc * out_len + offs,
                 out_val.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.has_bias = bias

        # Weight layout: [out_channels, in_channels // groups, kernel_size]
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        out_len = (x.shape[-1] + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((x.shape[0], self.out_channels, out_len), dtype=x.dtype, device=x.device)
        grid = (x.shape[0] * self.out_channels,)
        _conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            x.shape[0], self.in_channels, self.out_channels,
            x.shape[-1], self.kernel_size, self.stride, self.padding, self.dilation,
            BLOCK_W=128,
            HAS_BIAS=self.has_bias,
        )
        return out
