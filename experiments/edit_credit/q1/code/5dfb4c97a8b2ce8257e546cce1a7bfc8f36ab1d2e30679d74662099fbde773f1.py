import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, N, outer_size, BLOCK_N: tl.constexpr):
    # Each program handles one outer index (over dim 0*2 + dim2*3 flattened)
    # x shape: [64, 128, 512, 1024], reduce over dim=1 (size 128)
    # outer index maps to (dim0, dim2) pair
    # x is contiguous: [64, 128, 512, 1024]
    # For a given (i0, i2), the dim=1 slice is at offset i0*128*512*1024 + i2*1024
    # and spans 128 elements along dim=1, each separated by 512*1024
    prog = tl.program_id(0)
    # prog indexes over 64*512 = 32768 outer combinations
    i0 = prog // 512
    i2 = prog % 512
    base = i0 * 128 * 512 * 1024 + i2 * 1024
    # Load along dim=1: 128 elements, each at base + i1 * 512 * 1024
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + base + offs * 512 * 1024, mask=mask, other=float('-inf'))
    result = tl.log2(tl.max(vals, axis=0))
    # Store to output: shape [64, 1, 512, 1024], at (i0, 0, i2, 0)
    out_base = i0 * 512 * 1024 + i2 * 1024
    tl.store(out_ptr + out_base, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((64, 1, 512, 1024), device=x.device, dtype=x.dtype)
        _max_log2_kernel[(32768,)](x, out, 128, 32768, BLOCK_N=128)
        return out
