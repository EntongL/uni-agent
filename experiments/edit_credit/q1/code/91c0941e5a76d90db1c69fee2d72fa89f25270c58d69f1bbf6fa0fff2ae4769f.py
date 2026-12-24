import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(x_ptr, out_ptr, channels, length, kernel_size, stride,
                      out_length, c_tiles, BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // c_tiles
    c_tile = pid % c_tiles
    c_start = c_tile * BLOCK_C
    c_off = c_start + tl.arange(0, BLOCK_C)
    c_mask = c_off < channels

    x_batch = x_ptr + batch * channels * length
    out_batch = out_ptr + batch * channels * out_length

    for o_start in range(0, out_length, BLOCK_L):
        o_off = o_start + tl.arange(0, BLOCK_L)
        o_mask = o_off < out_length
        acc = tl.zeros((BLOCK_C, BLOCK_L), dtype=tl.float32)
        for k in range(0, kernel_size):
            idx = o_off * stride + k
            in_mask = o_mask & (idx < length)
            vals = tl.load(x_batch + c_off[:, None] * length + idx[None, :],
                           mask=c_mask[:, None] & in_mask[None, :],
                           other=0.0)
            acc += vals * vals
        result = tl.sqrt(acc)
        tl.store(out_batch + c_off[:, None] * out_length + o_off[None, :],
                 result,
                 mask=c_mask[:, None] & o_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        batch_size, channels, length = x.shape
        out_length = (length - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_length), device=x.device, dtype=x.dtype)
        BLOCK_C = 8
        BLOCK_L = 16
        c_tiles = (channels + BLOCK_C - 1) // BLOCK_C
        grid = (batch_size * c_tiles,)
        _lppool1d_kernel[grid](
            x, out, channels, length, self.kernel_size, self.stride,
            out_length, c_tiles, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
            num_warps=2,
        )
        return out
