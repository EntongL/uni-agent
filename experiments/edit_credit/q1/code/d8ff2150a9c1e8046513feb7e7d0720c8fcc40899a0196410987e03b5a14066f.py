import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    batch_size, in_channels, time_steps,
    kernel_size, stride, padding,
    out_time_steps,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one (batch, channel) pair and loops over output time steps
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)

    b = pid_bc // in_channels
    c = pid_bc % in_channels

    # Input pointer for this (b, c)
    x_base = X_ptr + b * in_channels * time_steps + c * time_steps

    # Output pointer for this (b, c, t_out)
    # We process BLOCK_SIZE output positions at a time
    t_out_offsets = pid_t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    t_out_mask = t_out_offsets < out_time_steps

    # For each output position t_out, the input window is:
    # t_in_start = t_out * stride - padding
    # t_in ranges from t_in_start to t_in_start + kernel_size - 1
    # We need to average over kernel_size elements, applying SELU first

    # SELU parameters
    alpha_selu = 1.67326324235437728837
    scale_selu = 1.050700987355480493419

    # Accumulate sum over kernel_size for each t_out
    # We'll loop over kernel_size elements
    acc = tl.zeros((BLOCK_SIZE,), dtype=X_ptr.dtype.element_ty)

    for k in tl.range(0, kernel_size):
        # Input position for this k and each t_out
        t_in = t_out_offsets * stride - padding + k
        # Mask: valid t_out and valid t_in
        t_in_mask = t_out_mask & (t_in >= 0) & (t_in < time_steps)
        # Load input values
        x_vals = tl.load(x_base + t_in, mask=t_in_mask, other=0.0)
        # Apply SELU: scale * max(min(x, 0), -alpha) + x
        selu_vals = scale_selu * tl.maximum(tl.minimum(x_vals, 0.0), -alpha_selu) + x_vals
        # Only count valid positions
        selu_vals = tl.where(t_in_mask, selu_vals, 0.0)
        acc += selu_vals

    # Average
    result = acc / kernel_size

    # Store output
    out_base = OUT_ptr + b * in_channels * out_time_steps + c * out_time_steps
    tl.store(out_base + t_out_offsets, result, mask=t_out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_ch, time_steps = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        out_time_steps = (time_steps + 2 * padding - kernel_size) // stride + 1

        x_contig = x.contiguous()
        out = torch.empty((batch_size, in_ch, out_time_steps), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 16
        grid = (batch_size * in_ch, triton.cdiv(out_time_steps, BLOCK_SIZE))
        _selu_avgpool1d_kernel[grid](
            x_contig, out,
            batch_size, in_ch, time_steps,
            kernel_size, stride, padding,
            out_time_steps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
