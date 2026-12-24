import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    N, C, L, L_out,
    stride_val, padding_val,
    KS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
):
    """Each program handles one (n, c, j) output element.
    AvgPool1d divides by kernel_size always (padded zeros included in average)."""
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_j = tl.program_id(2)

    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772840177495500274

    base_offset = pid_n * C * L + pid_c * L

    # Vectorized: load up to KS elements (KS is next_pow2(kernel_size))
    k_offsets = tl.arange(0, KS)
    in_positions = pid_j * stride_val + k_offsets - padding_val

    # Only first KERNEL_SIZE lanes are actual kernel positions
    kernel_mask = (k_offsets < KERNEL_SIZE)
    # Bounds: within actual input
    bounds_mask = (in_positions >= 0) & (in_positions < L)
    # Combined: this lane contributes to the sum
    valid_mask = kernel_mask & bounds_mask

    # Clamp to safe range for loading
    safe_pos = tl.maximum(in_positions, 0)
    safe_pos = tl.minimum(safe_pos, L - 1)

    # Load (safe_pos is always in [0, L-1])
    x_vals = tl.load(X_ptr + base_offset + safe_pos)

    # SELU
    selu_vals = tl.where(x_vals > 0, scale * x_vals, scale * alpha * (tl.exp(x_vals) - 1.0))

    # Only valid positions contribute; padded/out-of-kernel positions contribute 0
    selu_vals = tl.where(valid_mask, selu_vals, 0.0)

    total = tl.sum(selu_vals)

    # AvgPool1d always divides by kernel_size (not by valid count)
    result = total / KERNEL_SIZE

    out_idx = pid_n * C * L_out + pid_c * L_out + pid_j
    tl.store(OUT_ptr + out_idx, result.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        ks = self.kernel_size
        stride = self.stride
        padding = self.padding
        L_out = (L + 2 * padding - ks) // stride + 1

        x_contig = x.contiguous()
        out = torch.empty((N, C, L_out), dtype=x_contig.dtype, device=x_contig.device)

        KS_pow2 = triton.next_power_of_2(ks)

        grid = (N, C, L_out)
        _selu_avgpool1d_kernel[grid](
            x_contig, out,
            N, C, L, L_out,
            stride, padding,
            KS=KS_pow2,
            KERNEL_SIZE=ks,
        )
        return out
