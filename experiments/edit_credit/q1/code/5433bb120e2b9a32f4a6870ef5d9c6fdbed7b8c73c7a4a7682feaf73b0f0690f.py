import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(inp, out, total_complex, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # total complex elements; each program handles a contiguous chunk
    per_prog = total_complex // nprog
    start = pid * per_prog
    # loop in tiles of TILE complex elements
    for i in range(start, start + per_prog, TILE):
        offs = tl.arange(0, TILE)
        base = i + offs
        real = tl.load(inp + base * 2)
        imag = tl.load(inp + base * 2 + 1)
        er = tl.exp(real)
        tl.store(out + base * 2, er * tl.cos(imag))
        tl.store(out + base * 2 + 1, er * tl.sin(imag))


def run(inp):
    total = inp.numel()
    fp = inp.view(torch.float32)
    out_shape = inp.shape + (2,)
    out = torch.empty(out_shape, dtype=torch.float32, device=inp.device)
    grid = (256,)
    _kernel[grid](fp, out, total, TILE=128)
    return out


class ModelNew(nn.Module):
    def forward(self, x):
        return run(x)
