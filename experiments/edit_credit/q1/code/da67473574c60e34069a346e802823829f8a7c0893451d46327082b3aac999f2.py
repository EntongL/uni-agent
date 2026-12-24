import torch
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr,  # input: [N, C, T_in] contiguous
    Y_ptr,  # output: [N, C, T_out] contiguous
    N, C, T_in, T_out,
    kernel_size: tl.constexpr,
    stride_val,
    padding_val,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_nc = tl.program_id(1)
    pid_n = pid_nc // C
    pid_c = pid_nc % C

    alpha_val = 1.0507010221481323
    scale_val = 1.0507009873554805

    # Base pointer for this (n, c) slice
    x_base = X_ptr + pid_n * (C * T_in) + pid_c * T_in
    y_base = Y_ptr + pid_n * (C * T_out) + pid_c * T_out

    t_out_offsets = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_out_mask = t_out_offsets < T_out

    # Base input position for each output: t_out * stride - padding
    base_pos = t_out_offsets.to(tl.int32) * stride_val - padding_val  # [BLOCK_T]

    acc = tl.zeros((BLOCK_T,), dtype=X_ptr.dtype.element_ty)

    for j in tl.static_range(kernel_size):
        in_pos = base_pos + j  # [BLOCK_T]
        valid = t_out_mask & (in_pos >= 0) & (in_pos < T_in)
        # Safe load position (clamp to 0 to avoid OOB)
        safe_pos = tl.where(valid, in_pos, 0)
        x_vals = tl.load(x_base + safe_pos, mask=valid, other=0.0)
        # SELU: scale * x if x >= 0, else scale * (alpha * (exp(x) - 1))
        selu_vals = tl.where(
            x_vals >= 0,
            scale_val * x_vals,
            scale_val * (alpha_val * (tl.exp(x_vals) - 1.0)),
        )
        acc += selu_vals

    result = acc / kernel_size
    tl.store(y_base + t_out_offsets, result, mask=t_out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Compute T_out
        # T_out = floor((T_in + 2*padding - kernel_size) / stride) + 1
        # We'll compute at forward time since T_in is known then

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T_in = x.shape
        T_out = (T_in + 2 * self.padding - self.kernel_size) // self.stride + 1

        y = torch.empty((N, C, T_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 32
        grid = (triton.cdiv(T_out, BLOCK_T), N * C)

        _selu_avgpool1d_kernel[grid](
            x, y,
            N, C, T_in, T_out,
            kernel_size=self.kernel_size,
            stride_val=self.stride,
            padding_val=self.padding,
            BLOCK_T=BLOCK_T,
        )
        return y
