import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel_v2(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, kernel_size,
    width, out_width,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
    KSIZE: tl.constexpr,
    IC: tl.constexpr,
):
    """
    Grid: (batch, cdiv(out_width, BLOCK_W), cdiv(out_channels, BLOCK_OC))
    Each program computes a (BLOCK_OC, BLOCK_W) tile of the output for one batch element.
    """
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc_start = pid_oc * BLOCK_OC
    w_start = pid_w * BLOCK_W

    oc_idx = oc_start + tl.arange(0, BLOCK_OC)
    w_idx = w_start + tl.arange(0, BLOCK_W)

    w_mask = w_idx < out_width

    # Load bias: shape (BLOCK_OC,)
    bias = tl.load(b_ptr + oc_idx)

    # Accumulate in float64 for precision, then cast back
    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float64)

    for k in tl.static_range(KSIZE):
        for ic in tl.static_range(IC):
            # x[b, ic, w_idx + k]: shape (BLOCK_W,)
            x_val = tl.load(
                x_ptr + pid_b * (IC * width) + ic * width + (w_idx + k),
                mask=w_mask,
                other=0.0,
            ).to(tl.float64)
            # w[oc, ic, k]: shape (BLOCK_OC,)
            w_val = tl.load(
                w_ptr + oc_idx * (IC * kernel_size) + ic * kernel_size + k
            ).to(tl.float64)
            acc += w_val[:, None] * x_val[None, :]

    acc += bias.to(tl.float64)[:, None]

    # Store
    out_ptrs = out_ptr + pid_b * (out_channels * out_width) + oc_idx[:, None] * out_width + w_idx[None, :]
    tl.store(out_ptrs, acc.to(x_ptr.dtype.element_ty), mask=w_mask[None, :])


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

        BLOCK_OC = min(64, out_channels)
        BLOCK_W = min(64, out_width)

        grid = (batch_size, triton.cdiv(out_width, BLOCK_W), triton.cdiv(out_channels, BLOCK_OC))

        _conv1d_kernel_v2[grid](
            x, w, b, out,
            batch_size, in_channels, out_channels, kernel_size,
            width, out_width,
            BLOCK_OC=BLOCK_OC,
            BLOCK_W=BLOCK_W,
            KSIZE=kernel_size,
            IC=in_channels,
        )

        return out
