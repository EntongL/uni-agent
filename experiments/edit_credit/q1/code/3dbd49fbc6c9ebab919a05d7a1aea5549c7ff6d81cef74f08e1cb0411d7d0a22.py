import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    x_ptr,
    out_ptr,
    R,          # rows = softmax dim (axis 0)
    C,          # cols = count_nonzero dim (axis 1)
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # One program per row tile.
    pid_r = tl.program_id(0)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = tl.arange(0, BLOCK_C)

    rmask = offs_r < R
    cmask = offs_c < C
    mask = rmask[:, None] & cmask[None, :]

    ptrs = x_ptr + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(ptrs, mask=mask, other=float("-inf"))

    # softmax over rows (axis 0, size R)
    x_max = tl.max(x, axis=0)            # (BLOCK_C,)
    exp_x = tl.exp(x - x_max[None, :])   # (BLOCK_R, BLOCK_C)
    denom = tl.sum(exp_x, axis=0)        # (BLOCK_C,)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sm = exp_x / denom[None, :]          # (BLOCK_R, BLOCK_C)

    # count_nonzero over cols (axis 1, size C) -> one value per row
    nz = (sm != 0.0).to(tl.int32)        # (BLOCK_R, BLOCK_C)
    cnt = tl.sum(nz, axis=1)             # (BLOCK_R,)

    optrs = out_ptr + offs_r
    tl.store(optrs, cnt, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, C = x.shape
        x = x.contiguous()
        out = torch.empty(R, device=x.device, dtype=torch.int32)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_R = 16
        grid = (triton.cdiv(R, BLOCK_R),)

        _softmax_count_nonzero_kernel[grid](
            x, out, R, C,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
