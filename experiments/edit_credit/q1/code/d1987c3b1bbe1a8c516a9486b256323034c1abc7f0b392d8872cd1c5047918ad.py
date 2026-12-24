import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repint_tan_kernel(x_ptr, out_ptr, csum_ptr, d0, d1, d2, R0, R1, R2, BLK: tl.constexpr):
    pid = tl.program_id(0)
    e = pid % R2
    f = (pid // R2) % R1
    g = pid // (R2 * R1)

    # src index of element g along the repeated dim (csum[g+1] > g >= csum[g]):
    c0 = tl.load(csum_ptr + g)
    c1 = tl.load(csum_ptr + g + 1)
    s = tl.where(c0 > g, g - c0, g - c1)

    src_off = s * d1 + g * d2 + f
    dst_off = (e * R1 + f) * R0 + g * R2

    offs = tl.arange(0, BLK)
    mask = offs < R2
    v = tl.load(x_ptr + src_off + offs, mask=mask)
    v = tl.sin(v) / tl.cos(v)
    tl.store(out_ptr + dst_off + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = self.repeat_interleave_values
        dim = self.repeat_interleave_dim

        # csum[k] = sum of r[:k]; r[k] = csum[k+1] - csum[k].  (int64 so indexing is exact)
        r64 = torch.as_tensor(r, dtype=torch.int64, device=x.device).reshape(-1)
        csum = torch.cat([torch.zeros(1, dtype=torch.int64, device=x.device),
                          torch.cumsum(r64, 0)]).contiguous()
        total = int(csum[-1].item())
        total = total if total > 0 else 1

        nd = x.dim()
        d = list(x.shape)
        dim = int(dim)
        if dim < 0:
            dim = dim + nd

        d0 = math.prod(d[:dim]) if dim > 0 else 1
        d1 = d[dim]
        d2 = math.prod(d[dim + 1:]) if dim + 1 < nd else 1

        if dim == 0:
            R0, R1, R2 = total, d1, d2
        else:
            R0, R1, R2 = d0, total, d2

        out_shape = (R0, R1, R2) if nd >= 3 else ((R0, R1) if nd == 2 else (R0,))
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLK = max(1, triton.next_power_of_2(R2))
        _repint_tan_kernel[(R0 * R1 * R2,)](x, out, csum, d0, d1, d2, R0, R1, R2, BLK=BLK)
        return out
