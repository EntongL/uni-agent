import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(x_ptr, out_ptr, batch_size, channels, length, kernel_size, stride, norm_type,
                      BLOCK_LEN: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) pair
    bc = pid
    b = bc // channels
    c = bc % channels

    # Input offset for this (batch, channel)
    x_offset = b * channels * length + c * length

    # Number of output positions
    num_out = (length - kernel_size) // stride + 1

    # Process output positions in blocks
    for out_start in range(0, num_out, BLOCK_LEN):
        out_idx = out_start + tl.arange(0, BLOCK_LEN)
        mask = out_idx < num_out

        # For each output position, compute the p-norm over the kernel window
        # input indices: out_idx * stride + j for j in [0, kernel_size)
        # Load the window: shape (BLOCK_LEN, kernel_size)
        window_indices = out_idx[:, None] * stride + tl.arange(0, kernel_size)[None, :]
        window_mask = mask[:, None]  # kernel_size is small, no need for extra masking if length is sufficient

        # Load values
        vals = tl.load(x_ptr + x_offset + window_indices, mask=window_mask, other=0.0)

        # Compute p-norm: (sum |x|^p)^(1/p)
        p_val = tl.abs(vals) ** norm_type
        result = tl.sum(p_val, axis=1) ** (1.0 / norm_type)

        # Store
        out_offset = b * channels * num_out + c * num_out
        tl.store(out_ptr + out_offset + out_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        batch_size, channels, length = x.shape
        num_out = (length - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, num_out), device=x.device, dtype=x.dtype)

        BLOCK_LEN = 32
        grid = (batch_size * channels,)
        _lppool1d_kernel[grid](
            x, out, batch_size, channels, length, self.kernel_size, self.stride, self.norm_type,
            BLOCK_LEN=BLOCK_LEN,
        )
        return out
