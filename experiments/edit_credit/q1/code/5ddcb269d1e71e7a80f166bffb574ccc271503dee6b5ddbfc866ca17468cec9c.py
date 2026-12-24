import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    B, C, L, O,
    kernel_size, stride, padding, dilation,
    K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    x_row = x_ptr + (pid_b * C + pid_c) * L
    out_row = out_ptr + (pid_b * C + pid_c) * O

    # source index in x for each kernel tap k
    start = pid_o * stride - padding
    k = tl.arange(0, K)
    x_idx = start + dilation * k
    k_mask = (k < kernel_size) & (x_idx >= 0) & (x_idx < L)

    vals = tl.load(x_row + x_idx, mask=k_mask, other=float("-inf"))
    vals = tl.sqrt(vals)
    val = tl.max(vals, axis=0)

    tl.store(out_row + pid_o, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        O = (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        K = max(16, triton.next_power_of_2(kernel_size))
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        grid = (B, C, O)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, O,
            kernel_size, stride, padding, dilation,
            K=K,
        )
        return out
