import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, width,
    kernel_size, stride, padding, dilation,
    has_bias,
    BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = tl.program_id(2)

    oc = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    oc_mask = oc < out_channels

    w_idx = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_idx < width

    # Grouped convolution mapping.
    ic_per_og = in_channels // out_channels
    oc_per_group = out_channels // in_channels
    group = oc // oc_per_group
    local_oc = oc - group * oc_per_group

    acc = tl.zeros((BLOCK_N, BLOCK_W), dtype=tl.float32)

    for ic in range(ic_per_og):
        gic = group * ic_per_og + ic
        for k in range(kernel_size):
            src = w_idx * stride - padding + k * dilation
            src_mask = (src >= 0) & (src < width)
            x = tl.load(
                x_ptr + (b * in_channels + gic) * width + src,
                mask=src_mask, other=0.0,
            )
            w = tl.load(
                w_ptr + (local_oc * ic_per_og + ic) * kernel_size + k,
                mask=oc_mask, other=0.0,
            )
            acc += x[None, :] * w[:, None]

    if has_bias:
        bias = tl.load(b_ptr + oc, mask=oc_mask, other=0.0)
        acc += bias[:, None]

    # Round half to even, matching torch.round / rint.
    acc = tl.math.round(acc)

    out_mask = oc_mask[:, None] & w_mask[None, :]
    tl.store(
        out_ptr + (b * out_channels + oc[:, None]) * width + w_idx[None, :],
        acc,
        mask=out_mask,
    )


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

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = (
            (width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1)
            // self.stride
            + 1
        )
        out = torch.empty(
            (batch_size, self.out_channels, out_width),
            device=x.device, dtype=torch.float32,
        )
        BLOCK_N = 16
        BLOCK_W = 128
        grid = (
            triton.cdiv(self.out_channels, BLOCK_N),
            triton.cdiv(out_width, BLOCK_W),
            batch_size,
        )
        bias_ptr = self.bias if self.has_bias else self.weight
        _conv1d_kernel[grid](
            x, self.weight, bias_ptr, out,
            batch_size, in_channels, self.out_channels, width,
            self.kernel_size, self.stride, self.padding, self.dilation,
            1 if self.has_bias else 0,
            BLOCK_N=BLOCK_N, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
