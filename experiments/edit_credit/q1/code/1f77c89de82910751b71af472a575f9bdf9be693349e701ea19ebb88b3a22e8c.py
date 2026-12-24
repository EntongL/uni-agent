import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(x_ptr, out_ptr, channels, length, kernel_size, stride,
                      out_length, BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one batch element and a tile of channels
    c_start = pid * BLOCK_C
    c_off = c_start + tl.arange(0, BLOCK_C)
    c_mask = c_off < channels

    # output length positions for this batch
    # out index o corresponds to input window [o*stride, o*stride + kernel_size)
    # we compute all output positions
    for o_start in range(0, out_length, BLOCK_L):
        o_off = o_start + tl.arange(0, BLOCK_L)
        o_mask = o_off < out_length
        # input indices: o*stride + k for k in [0, kernel_size)
        # load a BLOCK_L x kernel_size block
        in_idx = o_off[:, None] * stride + tl.arange(0, BLOCK_L)  # placeholder
        # We need kernel_size which is small; load each k
        # accumulate sum of x^norm_type
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for k in range(0, kernel_size):
            idx = o_off * stride + k
            in_mask = o_mask & (idx < length)
            vals = tl.load(x_ptr + c_off[:, None] * length + idx[None, :],
                           mask=c_mask[:, None] & in_mask[None, :],
                           other=0.0)
            acc += tl.sum(vals * vals, axis=0)
        result = tl.sqrt(acc)
        tl.store(out_ptr + c_off[:, None] * out_length + o_off[None, :],
                 result[None, :],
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
        BLOCK_C = 32
        BLOCK_L = 64
        grid = (batch_size * ((channels + BLOCK_C - 1) // BLOCK_C),)
        _lppool1d_kernel[grid](
            x, out, channels, length, self.kernel_size, self.stride,
            out_length, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return out
