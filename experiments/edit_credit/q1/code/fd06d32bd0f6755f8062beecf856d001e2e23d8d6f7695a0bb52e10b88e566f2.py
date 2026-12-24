import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(
    x_ptr, out_ptr,
    M,          # total output rows = B * R
    C,          # columns
    R,          # repeat_times
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_start = pid_r * BLOCK_R
    c_start = pid_c * BLOCK_C

    r_off = r_start + tl.arange(0, BLOCK_R)
    c_off = c_start + tl.arange(0, BLOCK_C)

    # out[r, c] = relu(x[r // R, c])
    src_r = r_off // R

    r_mask = r_off < M
    c_mask = c_off < C
    mask = r_mask[:, None] & c_mask[None, :]

    offs = src_r[:, None] * C + c_off[None, :]
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)

    out_offs = r_off[:, None] * C + c_off[None, :]
    tl.store(out_ptr + out_offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = int(self.repeat_times)
        x = x.contiguous()
        B, C = x.shape
        M = B * R
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)

        BLOCK_R = 32
        BLOCK_C = 64
        grid = (triton.cdiv(M, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _repeat_interleave_relu_kernel[grid](
            x, out, M, C, R,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out


# Reference-compatible entry for KernelGYM introspection if needed.
batch_size = 16
input_size = 256
repeat_times = 3


def get_inputs():
    return [torch.randn(batch_size, input_size)]


def get_init_inputs():
    return [repeat_times]
