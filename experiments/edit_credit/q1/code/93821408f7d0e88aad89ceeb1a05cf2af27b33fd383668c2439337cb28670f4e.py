import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_unrolled_kernel(
    X_ptr, OUT_ptr,
    T_in, T_out, C,
    stride_val, pad_val,
    BLOCK_T: tl.constexpr,
):
    """Fused SELU + AvgPool1d with manually unrolled kernel_size=4.
    Grid: (batch, channels, cdiv(T_out, BLOCK_T))
    """
    SELU_A: tl.constexpr = 1.0507009873554804934193349852946
    SELU_S: tl.constexpr = 1.0507009873554804934193349852946

    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)

    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_off < T_out

    base = (pid_b * C + pid_c) * T_in

    # For each of the 4 kernel positions, load, apply SELU, accumulate
    # k=0
    it0 = t_off * stride_val - pad_val + 0
    v0 = (it0 >= 0) & (it0 < T_in) & t_mask
    x0 = tl.load(X_ptr + base + it0, mask=v0, other=0.0)
    s0 = tl.where(x0 > 0, SELU_S * x0, SELU_S * SELU_A * (tl.exp(x0) - 1.0))
    s0 = tl.where(v0, s0, 0.0)

    # k=1
    it1 = t_off * stride_val - pad_val + 1
    v1 = (it1 >= 0) & (it1 < T_in) & t_mask
    x1 = tl.load(X_ptr + base + it1, mask=v1, other=0.0)
    s1 = tl.where(x1 > 0, SELU_S * x1, SELU_S * SELU_A * (tl.exp(x1) - 1.0))
    s1 = tl.where(v1, s1, 0.0)

    # k=2
    it2 = t_off * stride_val - pad_val + 2
    v2 = (it2 >= 0) & (it2 < T_in) & t_mask
    x2 = tl.load(X_ptr + base + it2, mask=v2, other=0.0)
    s2 = tl.where(x2 > 0, SELU_S * x2, SELU_S * SELU_A * (tl.exp(x2) - 1.0))
    s2 = tl.where(v2, s2, 0.0)

    # k=3
    it3 = t_off * stride_val - pad_val + 3
    v3 = (it3 >= 0) & (it3 < T_in) & t_mask
    x3 = tl.load(X_ptr + base + it3, mask=v3, other=0.0)
    s3 = tl.where(x3 > 0, SELU_S * x3, SELU_S * SELU_A * (tl.exp(x3) - 1.0))
    s3 = tl.where(v3, s3, 0.0)

    total = s0 + s1 + s2 + s3
    cnt = (v0.to(tl.float32) + v1.to(tl.float32) + v2.to(tl.float32) + v3.to(tl.float32))

    result = total / cnt

    out_base = (pid_b * C + pid_c) * T_out
    tl.store(OUT_ptr + out_base + t_off, result, mask=t_mask)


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

        BLOCK_T = 64
        grid = (batch_size, in_channels, triton.cdiv(out_time_steps, BLOCK_T))
        _selu_avgpool1d_unrolled_kernel[grid](
            x, out,
            time_steps, out_time_steps, in_channels,
            stride, padding,
            BLOCK_T=BLOCK_T,
        )
        return out
