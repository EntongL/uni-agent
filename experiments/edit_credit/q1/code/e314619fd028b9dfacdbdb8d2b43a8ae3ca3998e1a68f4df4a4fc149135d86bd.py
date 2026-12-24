import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_fmod_kernel(x_ptr, out_ptr, n_tiles, add_value, fmod_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    for tile in range(tl.program_id(0), n_tiles, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        a = x + add_value
        y = a - fmod_value * tl.floor(a / fmod_value)
        tl.store(out_ptr + offs, y)


class ModelNew(nn.Module):
    def __init__(self, add_value, fmod_value):
        super().__init__()
        self.add_value = add_value
        self.fmod_value = fmod_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        n_tiles = triton.cdiv(n_elements, BLOCK)
        grid = (256,)
        _add_fmod_kernel[grid](
            x, out, n_tiles, self.add_value, self.fmod_value,
            BLOCK=BLOCK,
        )
        return out
