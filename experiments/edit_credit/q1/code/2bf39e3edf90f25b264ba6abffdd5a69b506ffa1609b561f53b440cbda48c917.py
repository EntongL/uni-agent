import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(x_ptr, out_ptr, xor_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    tile = BLOCK_SIZE * tl.num_programs(0)
    base = pid * BLOCK_SIZE
    x0 = tl.load(x_ptr + base)
    mask0 = base < N
    xr = x0.to(tl.uint32, bitcast=True) ^ xor_value.to(tl.uint32, bitcast=True)
    x_xor = xr.to(tl.int32, bitcast=True)
    r0 = tl.where(x_xor > 0, x0, x_xor)
    tl.store(out_ptr + base, r0, mask=mask0)
    for start in tl.range(base + BLOCK_SIZE, N, tile):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        xr = x.to(tl.uint32, bitcast=True) ^ xor_value.to(tl.uint32, bitcast=True)
        x_xor = xr.to(tl.int32, bitcast=True)
        r = tl.where(x_xor > 0, x, x_xor)
        tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        out = torch.empty_like(x)
        x32 = x.contiguous()
        n = x32.numel()
        if n == 0:
            return out
        xor_value = int(self.bitwise_xor_value)
        BLOCK_SIZE = 1024
        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _xor_where_kernel[grid](x32, out, xor_value, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
