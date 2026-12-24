import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, numel):
    # x is complex64 stored as interleaved float32 pairs in memory
    # We view x as a float32 tensor of size 2*numel
    # x_ptr points to the underlying float32 data
    # For complex element i: real = x[2*i], imag = x[2*i+1]
    # exp(a+bi) = exp(a)*(cos(b) + i*sin(b))
    # output: out[2*i] = exp(a)*cos(b), out[2*i+1] = exp(a)*sin(b)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    TILE = 1024
    for tile_idx in range(pid, numel // TILE, num_progs):
        base = tile_idx * TILE
        offs = base + tl.arange(0, TILE)
        mask = offs < numel
        # load real and imag parts from interleaved complex64
        real = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
        imag = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
        # compute exp(a+bi) = exp(a)*(cos(b) + i*sin(b))
        exp_a = tl.exp(real)
        out_real = exp_a * tl.cos(imag)
        out_imag = exp_a * tl.sin(imag)
        # store to output
        tl.store(out_ptr + 2 * offs, out_real, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, out_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        # view x as float32 to pass to triton (complex64 is 2x float32 in memory)
        x_float = x.view(torch.float32)
        grid = (256,)
        _exp_view_as_real_kernel[grid](x_float, out, numel)
        return out
