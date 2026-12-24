import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel3(x_ptr, out_ptr, N, s0, s1, s2, shift, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off
        r = idx % s2
        idx1 = idx // s2
        c = idx1 % s1
        b = idx1 // s1
        # source coord along dim; use floor-mod to handle negative indices
        if dim == 0:
            sb = (b - shift) % s0
            sb = tl.where(sb < 0, sb + s0, sb)
            sc = c
            sr = r
        elif dim == 1:
            sb = b
            sc = (c - shift) % s1
            sc = tl.where(sc < 0, sc + s1, sc)
            sr = r
        else:
            sb = b
            sc = c
            sr = (r - shift) % s2
            sr = tl.where(sr < 0, sr + s2, sr)
        src = (sb * s1 + sc) * s2 + sr
        val = tl.load(x_ptr + src)
        tl.store(out_ptr + idx, val * val)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        N = x.numel()
        if x.dim() == 3:
            s0, s1, s2 = shape[0], shape[1], shape[2]
        elif x.dim() == 2:
            s0, s1, s2 = shape[0], shape[1], 1
        else:
            s0, s1, s2 = shape[0], 1, 1
        BLOCK = 128
        grid = (256,)
        _roll_pow_kernel3[grid](
            x, out, N, s0, s1, s2, self.shift, self.dim,
            BLOCK=BLOCK,
        )
        return out
