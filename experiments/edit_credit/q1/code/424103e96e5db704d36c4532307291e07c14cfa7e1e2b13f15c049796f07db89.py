import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    x_ptr, out_ptr,
    N, L_in, L_out,
    kernel_size, stride, padding,
    KS: tl.constexpr,
):
    pid_m = tl.program_id(0)  # batch
    pid_n = tl.program_id(1)  # channel
    pid_l = tl.program_id(2)  # output position in L

    # Input start position (accounting for padding)
    in_l_start = pid_l * stride - padding

    # Use a vector of size KS to load all kernel positions at once
    k_offsets = tl.arange(0, KS)
    in_l_positions = in_l_start + k_offsets

    # Mask: valid kernel offset AND valid input position
    valid_k = (k_offsets < kernel_size)
    valid_pos = (in_l_positions >= 0) & (in_l_positions < L_in)
    mask = valid_k & valid_pos

    # Load all kernel positions for this (batch, channel, out_l)
    addr = x_ptr + (pid_m * N + pid_n) * L_in + in_l_positions
    vals = tl.load(addr, mask=mask, other=0.0)

    # Apply SELU elementwise using NPU-matching constants
    # Positive branch: scale * x where scale = 1.0507010221481323 (f32)
    # Negative branch: C * (exp(x) - 1) where C = 1.7580993175506592 (f32)
    selu_pos = 1.0507010221481323 * vals
    selu_neg = 1.7580993175506592 * (tl.exp(vals) - 1.0)
    selu_vals = tl.where(vals > 0.0, selu_pos, selu_neg)
    # Zero out invalid positions
    selu_vals = tl.where(mask, selu_vals, 0.0)

    # Average pool: sum and divide by kernel_size
    result = tl.sum(selu_vals, axis=0) / kernel_size

    # Store output
    out_addr = out_ptr + (pid_m * N + pid_n) * L_out + pid_l
    tl.store(out_addr, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L_in = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        L_out = (L_in + 2 * padding - kernel_size) // stride + 1

        x_contig = x.contiguous()
        out = torch.empty((B, C, L_out), dtype=x_contig.dtype, device=x_contig.device)

        # KS must be a power of 2 for tl.arange
        KS = triton.next_power_of_2(kernel_size)

        grid = (B, C, L_out)
        _selu_avgpool1d_kernel[grid](
            x_contig, out,
            C, L_in, L_out,
            kernel_size, stride, padding,
            KS=KS,
        )
        return out
