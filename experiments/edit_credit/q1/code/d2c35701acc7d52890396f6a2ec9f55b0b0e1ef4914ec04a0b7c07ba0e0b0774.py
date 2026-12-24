import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X, OUT,
    R: tl.constexpr, C: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_r = offs_r < R
    mask_c = offs_c < C
    mask = mask_r[:, None] & mask_c[None, :]

    ptr = X + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(ptr, mask=mask, other=float("-inf"))

    # softmax along dim 0 (rows / axis R)
    x_max = tl.max(x, axis=0)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    e = tl.exp(x - x_max[None, :])
    e_sum = tl.sum(e, axis=0)
    s = e / e_sum[None, :]

    # count_nonzero along dim 1 (cols / axis C)
    nonzero = (s != 0.0).to(tl.int64)
    cnt = tl.sum(nonzero, axis=1)

    out_ptr = OUT + offs_r
    tl.store(out_ptr, cnt, mask=mask_r)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty((R,), device=x.device, dtype=torch.int64)

        BLOCK_R = 64
        BLOCK_C = 128
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _softmax_count_nonzero_kernel[grid](
            x, out, R=R, C=C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
