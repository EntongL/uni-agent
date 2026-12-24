import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(out_ptr, x_ptr, B, H, W, s0, s1, TILE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = B * H * W
    elems_per_prog = total // num_progs
    base = pid * elems_per_prog
    for off in range(base, base + elems_per_prog, TILE):
        o = off + tl.arange(0, TILE)
        i = o // (H * W)
        j = (o // W) % H
        k = o % W
        src_i = (i - s0) % B
        src_j = (j - s1) % H
        src_idx = src_i * H * W + src_j * W + k
        vals = tl.load(x_ptr + src_idx)
        tl.store(out_ptr + o, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        _roll_kernel[(256,)](out, x, B, H, W, self.shift[0], self.shift[1], TILE=256)
        return out
