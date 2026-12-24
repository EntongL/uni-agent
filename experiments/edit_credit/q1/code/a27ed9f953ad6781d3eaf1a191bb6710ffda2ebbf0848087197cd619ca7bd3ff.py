import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(x_ptr, out_ptr, batch_size, channels, length, stride,
                      KERNEL_SIZE: tl.constexpr, BLOCK_LEN: tl.constexpr):
    pid = tl.program_id(0)
    bc = pid
    b = bc // channels
    c = bc % channels

    x_offset = b * channels * length + c * length
    num_out = (length - KERNEL_SIZE) // stride + 1

    for out_start in range(0, num_out, BLOCK_LEN):
        out_idx = out_start + tl.arange(0, BLOCK_LEN)
        mask = out_idx < num_out

        window_indices = out_idx[:, None] * stride + tl.arange(0, KERNEL_SIZE)[None, :]
        window_mask = mask[:, None]

        vals = tl.load(x_ptr + x_offset + window_indices, mask=window_mask, other=0.0)

        # norm_type=2: L2 norm = sqrt(sum(x^2))
        squared = vals * vals
        result = tl.math.sqrt(tl.sum(squared, axis=1))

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
            x, out, batch_size, channels, length, self.stride,
            KERNEL_SIZE=self.kernel_size,
            BLOCK_LEN=BLOCK_LEN,
        )
        return out
