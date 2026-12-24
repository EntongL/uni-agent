import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_channels, out_channels, width,
    kernel_size, stride, padding,
    BLOCK_W: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = pid % out_channels
    n = pid // out_channels

    out_width = (width + 2 * padding - kernel_size) // stride + 1

    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    for k in range(kernel_size):
        in_pos = w_off * stride - padding + k
        in_mask = w_mask & (in_pos >= 0) & (in_pos < width)
        for ic_start in range(0, in_channels, BLOCK_IC):
            ic_off = ic_start + tl.arange(0, BLOCK_IC)
            ic_mask = ic_off < in_channels
            # Load x values: [BLOCK_IC, BLOCK_W]
            x_vals = tl.load(
                x_ptr + n * in_channels * width + ic_off[:, None] * width + in_pos[None, :],
                mask=ic_mask[:, None] & in_mask[None, :],
                other=0.0,
            )
            # Load weight values: [BLOCK_IC]
            w_vals = tl.load(
                w_ptr + oc * in_channels * kernel_size + ic_off * kernel_size + k,
                mask=ic_mask,
                other=0.0,
            )
            acc += tl.sum(x_vals * w_vals[:, None], axis=0)

    bias = tl.load(b_ptr + oc)
    acc += bias
    result = tl.log(1.0 + tl.exp(acc))
    tl.store(
        out_ptr + n * out_channels * out_width + oc * out_width + w_off,
        result,
        mask=w_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty(
            (batch_size, self.out_channels, out_width),
            device=x.device, dtype=torch.float32,
        )
        w = self.conv1d.weight
        b = self.conv1d.bias

        BLOCK_W = 128
        BLOCK_IC = 32
        grid = (batch_size * self.out_channels,)
        _conv1d_softplus_kernel[grid](
            x, w, b, out,
            in_channels, self.out_channels, width,
            self.kernel_size, self.stride, self.padding,
            BLOCK_W=BLOCK_W,
            BLOCK_IC=BLOCK_IC,
        )
        return out
