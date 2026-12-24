import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_flat(x_ptr, out_ptr,
                                N, n, R, after,
                                BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    src = (pid // R) * after + (pid % after)
    dst = pid * after
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    v = tl.load(x_ptr + src + offs, mask=m)
    tl.store(out_ptr + dst + offs, tl.sin(v) / tl.cos(v), mask=m)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)
        nd = x.dim()
        d = dim + nd if dim < 0 else dim
        x = x.contiguous()
        shp = list(x.shape)
        n = shp[d]
        after = int(torch.tensor(shp[d + 1:]).prod()) if d + 1 < nd else 1
        before = int(torch.tensor(shp[:d]).prod()) if d > 0 else 1
        N = after
        n_out = n * R
        x2 = x.view(before, n, after)
        o2 = torch.empty((before, n_out, after), dtype=x.dtype, device=x.device)
        x3 = x2.view(-1, N)
        o3 = o2.view(-1, N)
        BLOCK_N = triton.next_power_of_2(N)
        _repeat_interleave_tan_flat[(before * n_out,)](
            x3, o3, N, n, R, after, BLOCK_N)
        return o2.view(*shp[:d], n_out, *shp[d + 1:])
