import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, width,
    kernel_size, stride, padding, dilation,
    BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)

    oc = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    oc_mask = oc < out_channels

    w_idx = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_idx < width

    acc = tl.zeros((BLOCK_N, BLOCK_W), dtype=tl.float32)

    for ic in range(in_channels):
        for k in range(kernel_size):
            src = w_idx * stride - padding + k * dilation
            src_mask = (src >= 0) & (src < width)
            x = tl.load(
                x_ptr + ic * width + src,
                mask=src_mask, other=0.0,
            )
            w = tl.load(
                w_ptr + oc * in_channels * kernel_size + ic * kernel_size + k,
                mask=oc_mask, other=0.0,
            )
            acc += x[None, :] * w[:, None]

    bias = tl.load(b_ptr + oc, mask=oc_mask, other=0.0)
    acc += bias[:, None]

    # round-half-away-from-zero via floor(x + 0.5)
    acc = tl.floor(acc + 0.5)

    out_mask = oc_mask[:, None] & w_mask[None, :]
    tl.store(
        out_ptr + oc[:, None] * width + w_idx[None, :],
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
        self._w_init = None

        # Use nn.Conv1d's default weight init to match the reference exactly.
        # kaiming_uniform_(a=0): bound = sqrt(1/fan_in), uniform(-bound, bound)
        conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias,
        )
        self.weight = nn.Parameter(conv.weight)
        if bias:
            self.bias = nn.Parameter(conv.bias)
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
        BLOCK_N = 32
        BLOCK_W = 64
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
            BLOCK_N=BLOCK_N, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
