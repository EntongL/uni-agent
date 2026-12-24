import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_kernel(x_ptr, out_ptr, batch, channels, time_steps, kernel_size,
                       BLOCK_T: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_bc = tl.program_id(1)
    b = pid_bc // channels
    c = pid_bc % channels

    t_start = pid_t * BLOCK_T
    t_end = t_start + BLOCK_T

    # output length = time_steps - kernel_size + 1
    out_len = time_steps - kernel_size + 1

    # For each output position o in [t_start, t_end), sum x[o .. o+kernel_size-1]
    # We process output positions in a block.
    offs_o = t_start + tl.arange(0, BLOCK_T)
    mask_o = offs_o < out_len

    # Load the window: for each output o, we need x[o + k] for k in [0, kernel_size)
    # x is [batch, channels, time_steps], contiguous
    # x[b, c, t] is at offset b*channels*time_steps + c*time_steps + t
    base = (b * channels + c) * time_steps

    # Sum over kernel_size
    acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
    for k in range(kernel_size):
        offs_t = offs_o + k
        mask_t = mask_o & (offs_t < time_steps)
        vals = tl.load(x_ptr + base + offs_t, mask=mask_t, other=0.0)
        acc += vals

    result = acc / kernel_size
    tl.store(out_ptr + base + offs_o, result, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        batch, channels, time_steps = x.shape
        out_len = time_steps - self.kernel_size + 1
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)

        BLOCK_T = 64
        grid = (triton.cdiv(out_len, BLOCK_T), batch * channels)
        _avgpool1d_kernel[grid](
            x, out, batch, channels, time_steps, self.kernel_size,
            BLOCK_T=BLOCK_T,
        )
        return out
