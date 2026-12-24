import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(out_ptr, x_ptr, B, H, W, s0, s1, TILE_W: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = B * W * H
    elems_per_prog = total // num_progs
    base = pid * elems_per_prog
    for off in range(base, base + elems_per_prog, TILE_W):
        o = off + tl.arange(0, TILE_W)
        i = o // (H * W)
        rem = o - i * H * W
        j = rem // W
        k = rem - j * W
        si = i - s0
        si = tl.where(si < 0, si + B, si)
        sj = j - s1
        sj = tl.where(sj < 0, sj + H, sj)
        src_idx = si * H * W + sj * W + k
        vals = tl.load(x_ptr + src_idx)
        tl.store(out_ptr + o, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.zeros_like(x)
        B, H, W = x.shape
        _roll_kernel[(256,)](out, x, B, H, W, self.shift[0], self.shift[1], TILE_W=2048)
        return out
