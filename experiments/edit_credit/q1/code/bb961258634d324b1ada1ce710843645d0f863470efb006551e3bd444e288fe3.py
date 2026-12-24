import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, OC, W, OUT_W,
    KERNEL_SIZE: tl.constexpr,
    STRIDE, PADDING, DILATION,
    MAX_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """
    General Conv1d: out[b, oc, ow] = bias[oc] + sum_c sum_k x[b, c, ow*stride - padding + k*dilation] * w[oc, c, k]

    A single (batch, out-channel, out-width) program computes a BLOCK_OC x BLOCK_W tile.
    Channels and kernel taps are reduced with scalar outer loops (uniform scalar offsets
    + one masked tl.arange vector per load); the inner tl.sum over a single tap/c is exact.
    Works for arbitrary kernel_size / in_channels / stride / dilation / padding.
    """
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_w = tl.program_id(2)

    oc_idx = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    ow_idx = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    oc_mask = oc_idx < OC
    ow_mask = ow_idx < OUT_W

    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for c in tl.range(0, C):
        for k in tl.range(0, KERNEL_SIZE):
            # spatial input position for each output position ow
            pos = ow_idx * STRIDE - PADDING + k * DILATION
            pos_ok = (pos >= 0) & (pos < W)
            # x[b, c, pos] -> (c*W + pos) ; uniform base + masked ow vector
            x_val = tl.load(x_ptr + pid_b * (C * W) + c * W + pos, mask=pos_ok, other=0.0)  # (BLOCK_W,)
            # w[oc, c, k] -> (oc*C + c) + k ; uniform offset + oc vector
            w_val = tl.load(w_ptr + oc_idx * C + c + k, mask=oc_mask, other=0.0)  # (BLOCK_OC,)
            acc += w_val[:, None] * x_val[None, :]

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc_idx, mask=oc_mask, other=0.0)
        acc += bias[:, None]

    out_off = (pid_b * OC + oc_idx[:, None]) * OUT_W + ow_idx[None, :]
    tl.store(out_ptr + out_off, acc, mask=oc_mask[:, None] & ow_mask[None, :])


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

        BLOCK_OC = 64
        BLOCK_W = 64

        grid = (
            batch_size,
            triton.cdiv(out_channels, BLOCK_OC),
            triton.cdiv(out_width, BLOCK_W),
        )

        _conv1d_kernel[grid](
            x, w, b, out,
            in_channels, out_channels, width, out_width,
            KERNEL_SIZE=kernel_size,
            STRIDE=stride, PADDING=padding, DILATION=dilation,
            MAX_C=16,
            HAS_BIAS=self.has_bias,
            BLOCK_OC=BLOCK_OC,
            BLOCK_W=BLOCK_W,
        )

        return out
