import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_hardtanh_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, width,
    kernel_size, stride, padding, dilation,
    BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_b = tl.program_id(2)

    w_start = pid_w * BLOCK_W
    w_offsets = w_start + tl.arange(0, BLOCK_W)
    w_mask = w_offsets < width

    oc_start = pid_oc * BLOCK_OC
    oc_offsets = oc_start + tl.arange(0, BLOCK_OC)
    oc_mask = oc_offsets < out_channels

    x_base = x_ptr + pid_b * in_channels * width

    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)
    for k in range(kernel_size):
        in_pos = w_offsets * stride - padding + k * dilation
        in_mask = w_mask & (in_pos >= 0) & (in_pos < width)
        for ic in range(in_channels):
            x_val = tl.load(x_base + ic * width + in_pos, mask=in_mask, other=0.0)
            w_val = tl.load(w_ptr + oc_offsets * in_channels * kernel_size + ic * kernel_size + k,
                            mask=oc_mask, other=0.0)
            acc += tl.reshape(w_val, (BLOCK_OC, 1)) * tl.reshape(x_val, (1, BLOCK_W))

    bias = tl.load(b_ptr + oc_offsets, mask=oc_mask, other=0.0)
    acc += tl.reshape(bias, (BLOCK_OC, 1))

    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)

    out_base = out_ptr + pid_b * out_channels * width
    out_mask = w_mask & tl.reshape(oc_mask, (BLOCK_OC, 1))
    tl.store(out_base + oc_offsets[:, None] * width + w_offsets[None, :],
             acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        out_channels = self.conv1d.out_channels
        kernel_size = self.conv1d.kernel_size[0]
        stride = self.conv1d.stride[0]
        padding = self.conv1d.padding[0]
        dilation = self.conv1d.dilation[0]
        out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        BLOCK_OC = 64
        grid = (triton.cdiv(out_width, BLOCK_W), triton.cdiv(out_channels, BLOCK_OC), batch_size)

        _conv1d_hardtanh_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            batch_size, in_channels, out_channels, width,
            kernel_size, stride, padding, dilation,
            BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return out
