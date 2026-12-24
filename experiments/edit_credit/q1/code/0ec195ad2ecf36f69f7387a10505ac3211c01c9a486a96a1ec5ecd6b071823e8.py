import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _to_tf32(x):
    # Round an fp32 value to TF32 (10-bit mantissa) precision, round-to-nearest.
    # fp32 significand is 23 bits; TF32 keeps the top 10 mantissa bits, so the
    # low 13 bits are dropped. Add a rounding bias (half-ULP of the kept field)
    # before masking to implement round-to-nearest.
    xi = x.to(tl.int32, bitcast=True)
    rounded = (xi + 0x1000) & 0xFFFFE000
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _conv1d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    width,
    IN_CHANNELS: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = pid % OUT_CHANNELS
    n = pid // OUT_CHANNELS

    out_width = (width + 2 * PADDING - KERNEL_SIZE) // STRIDE + 1

    acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    for k in tl.static_range(KERNEL_SIZE):
        in_pos = tl.arange(0, BLOCK_W) * STRIDE - PADDING + k
        in_mask = (in_pos >= 0) & (in_pos < width)
        for ic in tl.static_range(IN_CHANNELS):
            x_val = tl.load(
                x_ptr + n * IN_CHANNELS * width + ic * width + in_pos,
                mask=in_mask, other=0.0,
            )
            w_val = tl.load(w_ptr + oc * IN_CHANNELS * KERNEL_SIZE + ic * KERNEL_SIZE + k)
            # The reference NPU conv1d multiplies in TF32; match that precision
            # on the operands so the accumulated result agrees within tolerance.
            acc = tl.fma(_to_tf32(x_val), _to_tf32(w_val), acc)

    bias = tl.load(b_ptr + oc)
    acc += bias
    result = tl.log(1.0 + tl.exp(acc))
    w_mask = tl.arange(0, BLOCK_W) < out_width
    tl.store(
        out_ptr + n * OUT_CHANNELS * out_width + oc * out_width + tl.arange(0, BLOCK_W),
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
        w = self.conv1d.weight.to(x.device)
        b = self.conv1d.bias.to(x.device)

        BLOCK_W = 512
        grid = (batch_size * self.out_channels,)
        _conv1d_softplus_kernel[grid](
            x, w, b, out,
            width,
            IN_CHANNELS=self.in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            STRIDE=self.stride,
            PADDING=self.padding,
            BLOCK_W=BLOCK_W,
        )
        return out
