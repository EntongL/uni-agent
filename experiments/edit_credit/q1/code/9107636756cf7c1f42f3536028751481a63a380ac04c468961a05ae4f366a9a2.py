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
    KS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Each program handles one (batch, channel) pair and a block of output time steps
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)

    b = pid_bc // in_channels
    c = pid_bc % in_channels

    # Input pointer for this (b, c)
    x_base = X_ptr + b * in_channels * time_steps + c * time_steps

    # SELU parameters
    alpha_selu: tl.constexpr = 1.67326324235437728837
    scale_selu: tl.constexpr = 1.050700987355480493419

    # Output time offsets for this block
    t_out_offsets = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_out_mask = t_out_offsets < out_time_steps

    # Kernel offsets
    k_offsets = tl.arange(0, KS)

    # 2D indices: [BLOCK_T, KS]
    # t_in[i, k] = t_out_offsets[i] * stride - padding + k_offsets[k]
    t_in_2d = t_out_offsets[:, None] * stride - padding + k_offsets[None, :]

    # Mask: valid t_out and valid t_in
    valid_t_out = t_out_mask[:, None]  # [BLOCK_T, 1]
    valid_t_in = (t_in_2d >= 0) & (t_in_2d < time_steps)  # [BLOCK_T, KS]
    mask_2d = valid_t_out & valid_t_in  # [BLOCK_T, KS]

    # Load input values: [BLOCK_T, KS]
    x_vals = tl.load(x_base + t_in_2d, mask=mask_2d, other=0.0)

    # Apply SELU: scale * max(min(x, 0), -alpha) + x
    selu_vals = scale_selu * tl.maximum(tl.minimum(x_vals, 0.0), -alpha_selu) + x_vals

    # Zero out invalid positions
    selu_vals = tl.where(mask_2d, selu_vals, 0.0)

    # Sum over kernel dimension (axis=1)
    acc = tl.sum(selu_vals, axis=1)  # [BLOCK_T]

    # Average
    result = acc / KS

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

        KS = kernel_size  # must be power of 2 for tl.arange, pad if needed
        # tl.arange requires power of 2
        KS_pow2 = triton.next_power_of_2(KS)
        BLOCK_T = 16

        grid = (batch_size * in_ch, triton.cdiv(out_time_steps, BLOCK_T))
        _selu_avgpool1d_kernel[grid](
            x_contig, out,
            batch_size, in_ch, time_steps,
            kernel_size, stride, padding,
            out_time_steps,
            KS=KS_pow2,
            BLOCK_T=BLOCK_T,
        )
        return out
