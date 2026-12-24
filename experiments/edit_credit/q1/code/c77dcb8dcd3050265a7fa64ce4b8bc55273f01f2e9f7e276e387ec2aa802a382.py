import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fmod_div_kernel(src, dst, total, div_val, mod_val, BLOCK_SIZE: tl.constexpr):
    pid0 = tl.program_id(0)
    idx = pid0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = idx < total
    raw = tl.load(src + idx, mask=valid, other=0.0)
    # torch.fmod uses truncation toward zero, not floor.
    q = raw / mod_val
    q_trunc = tl.where(raw >= 0, tl.floor(q), tl.ceil(q))
    remainder = raw - mod_val * q_trunc
    result = remainder / div_val
    tl.store(dst + idx, result, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        total = x.numel()
        block_size = 256
        num_blocks = (total + block_size - 1) // block_size
        fmod_div_kernel[(num_blocks,)](
            x,
            y,
            total,
            self.divisor,
            self.modulus,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
        return y
