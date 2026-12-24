import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_rand_kernel(X, Out, SPLIT_SIZE, BATCH, INPUT_SIZE,
                           BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr):
    b = tl.program_id(0)
    i0 = tl.program_id(1) * BLOCK_I
    cols = i0 + tl.arange(0, BLOCK_I)
    mask = cols < INPUT_SIZE
    x = tl.load(X + b * INPUT_SIZE + cols, mask=mask, other=0.0)
    # rand_like: deterministic per-element hash in [0,1)
    seed = (b * 1000003 + cols) & 0xFFFFFFFF
    seed = (seed ^ (seed >> 16)) & 0xFFFFFFFF
    seed = (seed * 0x45D9F3B) & 0xFFFFFFFF
    seed = (seed ^ (seed >> 16)) & 0xFFFFFFFF
    r = (seed & 0xFFFFFF) / 16777216.0
    diff = tl.abs(x - r)
    loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
    # split into two chunks of SPLIT_SIZE along dim 1, mean each
    in_first = cols < SPLIT_SIZE
    sum_first = tl.sum(tl.where(in_first & mask, loss, 0.0))
    sum_second = tl.sum(tl.where((~in_first) & mask, loss, 0.0))
    out_base = Out + b * 2
    tl.store(out_base + 0, sum_first / SPLIT_SIZE)
    tl.store(out_base + 1, sum_second / SPLIT_SIZE)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        batch, input_size = x.shape
        out = torch.empty(batch, 2, device=x.device, dtype=torch.float32)
        grid = (batch, 1)
        _smooth_l1_rand_kernel[grid](
            x, out, self.split_size, batch, input_size,
            BLOCK_B=1, BLOCK_I=input_size,
        )
        return out
