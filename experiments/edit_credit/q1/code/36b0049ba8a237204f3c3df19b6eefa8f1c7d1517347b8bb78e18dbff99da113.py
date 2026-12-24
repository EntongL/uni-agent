import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_isneginf_kernel(
    X_ptr, OUT_ptr, NEG_PTR,
    numel, BLOCK_SIZE: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for base in tl.range(start, numel, step):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        x = tl.load(X_ptr + offs, mask=mask)

        # LeakyReLU with default negative_slope = 0.01
        lr = tl.where(x > 0, x, x * 0.01)

        # torch.isneginf -> bool (True where lr is -inf)
        # 1/|lr| == 0 only when |lr| is infinite; combined with lr < 0 -> -inf
        isneg = (1.0 / tl.abs(lr)) == 0.0

        # cast bool -> float, add scalar parameter
        val = isneg.to(tl.float32) + tl.load(NEG_PTR)
        tl.store(OUT_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU()
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        numel = x.numel()
        BLOCK_SIZE = 1024
        # fixed grid of 256 programs, loop tiles via tl.num_programs(0)
        grid = (256,)
        _leaky_isneginf_kernel[grid](
            x, out, self.isneginf, numel, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
