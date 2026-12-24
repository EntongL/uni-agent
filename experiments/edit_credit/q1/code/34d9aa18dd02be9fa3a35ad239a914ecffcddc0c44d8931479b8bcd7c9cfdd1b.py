import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    x_ptr, out_ptr,
    M,  # batch * channels
    T,  # time_steps (input length)
    T_out,  # output length
    KERNEL_SIZE,
    STRIDE,
    PADDING,
    BLOCK_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)

    # SELU constants
    alpha = 1.0507010221481323
    scale = 1.0507009873554805

    # Output position in time dimension
    out_t_start = pid_t * BLOCK_T
    t_offsets = out_t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offsets < T_out

    # For each output position out_t, the input positions are:
    # in_t = out_t * STRIDE - PADDING + k, for k in [0, KERNEL_SIZE)
    # We need to load KERNEL_SIZE values for each output position

    # Base input position for each output t
    base_in_t = t_offsets * STRIDE - PADDING  # shape [BLOCK_T]

    # We'll accumulate sum over kernel dimension
    # For each k in kernel, load x[pid_m, base_in_t + k]
    acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(KERNEL_SIZE):
        in_t = base_in_t + k  # shape [BLOCK_T]
        # Valid if 0 <= in_t < T
        in_t_valid = (in_t >= 0) & (in_t < T) & t_mask
        # Clamp for safe loading
        in_t_clamped = tl.where(in_t_valid, in_t, 0)
        # Load: x is [M, T], we access x[pid_m, in_t_clamped]
        x_vals = tl.load(x_ptr + pid_m * T + in_t_clamped, mask=in_t_valid, other=0.0)
        # Apply SELU
        selu_vals = tl.where(x_vals > 0, x_vals, alpha * (tl.exp(x_vals) - 1))
        selu_vals = scale * selu_vals
        # Only add where valid (padding positions contribute 0 to sum but still count in denominator for AvgPool)
        acc += selu_vals

    # AvgPool1d with padding: the denominator is always KERNEL_SIZE
    # (PyTorch AvgPool1d counts padding zeros in the average by default, count_include_pad=True)
    result = acc / KERNEL_SIZE

    # Store output: out[pid_m, t_offsets]
    out_mask = t_mask
    tl.store(out_ptr + pid_m * T_out + t_offsets, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        M = B * C
        T_out = (T + 2 * self.padding - self.kernel_size) // self.stride + 1

        x_2d = x.reshape(M, T)
        out = torch.empty((M, T_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 16
        grid = (M, triton.cdiv(T_out, BLOCK_T))
        _selu_avgpool1d_kernel[grid](
            x_2d, out,
            M, T, T_out,
            self.kernel_size,
            self.stride,
            self.padding,
            BLOCK_T=BLOCK_T,
        )

        return out.reshape(B, C, T_out)
