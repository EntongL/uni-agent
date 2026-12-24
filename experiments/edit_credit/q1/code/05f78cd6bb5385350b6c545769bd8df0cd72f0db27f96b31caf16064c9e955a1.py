import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_kernel(XP, OP, total, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(XP + offs, mask=mask)
    lx = tl.log(x)
    res = tl.math.isnan(lx)
    tl.store(OP + offs, res, mask=mask)


@triton.jit
def _log_isnan_loop_kernel(XP, OP, total, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for blk in tl.range(start, total, step):
        offs = blk + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(XP + offs, mask=mask)
        lx = tl.log(x)
        res = tl.math.isnan(lx)
        tl.store(OP + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        if total <= (32 * BLOCK_SIZE):
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _log_isnan_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # fixed grid of programs, loop tiles with tl.num_programs(0)
            maxp = triton.cdiv(total, BLOCK_SIZE)
            nprog = 256 if maxp > 256 else maxp
            if nprog < 1:
                nprog = 1
            _log_isnan_loop_kernel[(nprog,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
