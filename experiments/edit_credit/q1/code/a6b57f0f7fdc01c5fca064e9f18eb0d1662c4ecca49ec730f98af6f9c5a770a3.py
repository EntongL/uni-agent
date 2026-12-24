import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, N, dim_size, shift, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off
        # compute source index for a roll along 'dim'
        # linear index -> (d0, d1, d2) with sizes (s0, s1, s2)
        # torch.roll shifts along dims=dim: out[d0,d1,d2] = x[src]
        # where src coordinate = (d - shift) mod size along dim
        # We compute in a generic way for up to 3 dims using sizes.
        # Since shape is fixed (1,5,5), handle general via strides passed?
        # Keep generic: use sizes s0,s1,s2 computed from N and dim_size.
        pass


@triton.jit
def _roll_pow_kernel3(x_ptr, out_ptr, N, s0, s1, s2, shift, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off
        r = idx % s2
        idx1 = idx // s2
        c = idx1 % s1
        b = idx1 // s1
        # output coord (b, c, r)
        # source coord along dim
        if dim == 0:
            sb = (b - shift) % s0
            sc = c
            sr = r
        elif dim == 1:
            sb = b
            sc = (c - shift) % s1
            sr = r
        else:
            sb = b
            sc = c
            sr = (r - shift) % s2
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
