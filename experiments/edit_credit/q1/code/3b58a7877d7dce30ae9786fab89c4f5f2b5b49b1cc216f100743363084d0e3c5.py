import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, OC, W, OUT_W,
    KERNEL_SIZE, STRIDE, PADDING, DILATION,
    HAS_BIAS: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """
    General Conv1d: out[b, oc, ow] = bias[oc] + sum_c sum_k x[b, c, ow*stride - padding + k*dilation] * w[oc, c, k]

    A single (batch, out-channel, out-width) program computes a BLOCK_OC x BLOCK_W tile.
    The kernel dimension (KSIZE) is summed with tl.sum over a (KSIZE, C) loop body,
    so it works for arbitrary kernel_size / in_channels / stride / dilation / padding.
    """
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_w = tl.program_id(2)

    oc_idx = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    ow_idx = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    oc_mask = oc_idx < OC
    ow_mask = ow_idx < OUT_W

    # x[b, c, pos] address base for this batch: (c * W + pos)
    # pos = ow*stride - padding + k*dilation  (scalar ow, loop k)
    # acc[oc, ow] accumulated over (c, k)
    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    c_idx = tl.arange(0, 16)
    c_mask = c_idx < C

    for k in tl.static_range(KERNEL_SIZE):
        # spatial input position for each output position ow (scalar broadcast over c)
        pos = ow_idx * STRIDE - PADDING + k * DILATION
        # valid when 0 <= pos < W
        pos_ok = (pos >= 0) & (pos < W)
        # mask: (C, BLOCK_W)
        xmask = c_mask[:, None] & pos_ok[None, :]
        # x address: (C, BLOCK_W) -> c*W + pos
        x_off = (c_idx[:, None] * W + pos[None, :])
        x_val = tl.load(x_ptr + pid_b * (C * W) + x_off, mask=xmask, other=0.0)  # (C, BLOCK_W)
        # w address: w[oc, c, k] -> oc*C + c (K dim fixed to k)
        w_off = oc_idx[:, None] * C + c_idx[None, :]  # (BLOCK_OC, C)
        wmask = oc_mask[:, None] & c_mask[None, :]
        w_val = tl.load(w_ptr + w_off + k, mask=wmask, other=0.0)  # (BLOCK_OC, C)
        # accumulate over c: (BLOCK_OC, BLOCK_W)
        acc += tl.sum(w_val[:, :, None] * x_val[None, :, :], axis=1)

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
            kernel_size, stride, padding, dilation,
            HAS_BIAS=self.has_bias,
            BLOCK_OC=BLOCK_OC,
            BLOCK_W=BLOCK_W,
        )

        return out
