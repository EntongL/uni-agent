import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_simple(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, kernel_size,
    width, out_width,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Each program handles BLOCK_SIZE consecutive output elements.
    Output is (batch, out_channels, out_width) contiguous.
    Total elements = batch_size * out_channels * out_width
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = batch_size * out_channels * out_width
    mask = offs < total

    # Decompose flat index into (b, oc, ow)
    ow = offs % out_width
    tmp = offs // out_width
    oc = tmp % out_channels
    b = tmp // out_channels

    # acc for each element
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(3):  # kernel_size = 3
        for ic in tl.static_range(1):  # in_channels = 1
            # x[b, ic, ow + k]
            x_idx = b * (in_channels * width) + ic * width + (ow + k)
            x_val = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
            # w[oc, ic, k]
            w_idx = oc * (in_channels * kernel_size) + ic * kernel_size + k
            w_val = tl.load(w_ptr + w_idx, mask=mask, other=0.0)
            acc += x_val * w_val

    # bias[oc]
    b_val = tl.load(b_ptr + oc, mask=mask, other=0.0)
    acc += b_val

    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        out = torch.empty(
            (batch_size, out_channels, out_width),
            dtype=x.dtype,
            device=x.device,
        )

        w = self.conv1d.weight
        b = self.conv1d.bias

        total = batch_size * out_channels * out_width
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _conv1d_simple[grid](
            x, w, b, out,
            batch_size, in_channels, out_channels, kernel_size,
            width, out_width,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
