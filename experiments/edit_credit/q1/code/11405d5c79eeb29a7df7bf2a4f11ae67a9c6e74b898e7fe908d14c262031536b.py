import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    batch_size, in_channels, time_steps,
    out_time_steps,
    stride, padding,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # SELU constants matching PyTorch nn.SELU
    SELU_ALPHA: tl.constexpr = 1.0507009873554804934193349852946
    SELU_SCALE: tl.constexpr = 1.0507009873554804934193349852946

    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)

    out_t_start = pid_t * BLOCK_T
    t_offsets = out_t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offsets < out_time_steps

    base_offset = (pid_b * in_channels + pid_c) * time_steps

    acc = tl.zeros((BLOCK_T,), dtype=X_ptr.dtype.element_ty)
    cnt = tl.zeros((BLOCK_T,), dtype=X_ptr.dtype.element_ty)

    for k in tl.static_range(KERNEL_SIZE):
        in_t = t_offsets * stride - padding + k
        in_t_valid = (in_t >= 0) & (in_t < time_steps) & t_mask
        x_vals = tl.load(X_ptr + base_offset + in_t, mask=in_t_valid, other=0.0)
        # SELU: scale * x if x > 0, scale * alpha * (exp(x) - 1) if x <= 0
        exp_x = tl.exp(x_vals)
        neg_part = SELU_SCALE * SELU_ALPHA * (exp_x - 1.0)
        pos_part = SELU_SCALE * x_vals
        selu_vals = tl.where(x_vals > 0, pos_part, neg_part)
        selu_vals = tl.where(in_t_valid, selu_vals, 0.0)
        acc += selu_vals
        cnt += tl.where(in_t_valid, 1.0, 0.0).to(X_ptr.dtype.element_ty)

    result = acc / cnt

    out_base = (pid_b * in_channels + pid_c) * out_time_steps
    tl.store(OUT_ptr + out_base + t_offsets, result, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, time_steps = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_time_steps = (time_steps + 2 * padding - kernel_size) // stride + 1

        x = x.contiguous()
        out = torch.empty((batch_size, in_channels, out_time_steps), dtype=x.dtype, device=x.device)

        BLOCK_T = 16
        grid = (batch_size, in_channels, triton.cdiv(out_time_steps, BLOCK_T))
        _selu_avgpool1d_kernel[grid](
            x, out,
            batch_size, in_channels, time_steps,
            out_time_steps,
            stride, padding,
            KERNEL_SIZE=kernel_size,
            BLOCK_T=BLOCK_T,
        )
        return out
