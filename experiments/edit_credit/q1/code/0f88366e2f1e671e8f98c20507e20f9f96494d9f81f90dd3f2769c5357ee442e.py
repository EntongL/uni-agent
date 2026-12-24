import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    x_ptr,
    out_ptr,
    R,          # rows (softmax dim)
    C,          # cols (count_nonzero dim)
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # One program per column tile.
    pid_c = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    # mask rows
    rmask = offs_r < R
    # mask cols
    cmask = offs_c < C
    mask = rmask[:, None] & cmask[None, :]

    ptrs = x_ptr + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(ptrs, mask=mask, other=float("-inf"))

    # softmax over rows (axis 0)
    x_max = tl.max(x, axis=0)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    exp_x = tl.exp(x - x_max[None, :])
    denom = tl.sum(exp_x, axis=0)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sm = exp_x / denom[None, :]

    # count_nonzero over cols (axis 1): each element sm != 0
    nz = (sm != 0.0).to(tl.int32)
    cnt = tl.sum(nz, axis=1)  # shape (BLOCK_C,)

    optrs = out_ptr + offs_c
    tl.store(optrs, cnt, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, C = x.shape
        x = x.contiguous()
        out = torch.empty(C, device=x.device, dtype=torch.int32)

        BLOCK_R = triton.next_power_of_2(R)
        BLOCK_C = 32
        grid = (triton.cdiv(C, BLOCK_C),)

        _softmax_count_nonzero_kernel[grid](
            x, out, R, C,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
