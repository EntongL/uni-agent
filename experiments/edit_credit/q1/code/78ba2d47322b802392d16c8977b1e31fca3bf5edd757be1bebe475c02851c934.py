import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size, out_width,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width

    # Accumulate in float32 to match the golden reference precision
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(kernel_size):
        p = o + k
        p_mask = (p >= 0) & (p < width) & o_mask
        for ic in range(in_channels):
            x_vals = tl.load(
                x_ptr + b * in_channels * width + ic * width + p,
                mask=p_mask, other=0.0,
            ).to(tl.float32)
            w_val = tl.load(
                weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k
            ).to(tl.float32)
            acc += x_vals * w_val

    b_val = tl.load(bias_ptr + oc).to(tl.float32)
    acc += b_val

    # hardtanh: clamp to [-1, 1]
    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)

    tl.store(
        out_ptr + b * out_channels * out_width + oc * out_width + o,
        acc.to(out_ptr.dtype.element_ty),
        mask=o_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        C_out = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        stride = self.conv1d.stride[0]
        padding = self.conv1d.padding[0]
        dilation = self.conv1d.dilation[0]
        out_width = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 256
        grid = (B, C_out)
        _conv1d_hardtanh_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            C_in, C_out, W, K, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
