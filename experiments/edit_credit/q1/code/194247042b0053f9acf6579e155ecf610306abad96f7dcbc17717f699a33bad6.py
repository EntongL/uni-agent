import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repint_tan_kernel(x_ptr, out_ptr, csum_ptr,
                       d0, d1, d2,
                       R0, R1, R2,
                       BLK: tl.constexpr):
    pid = tl.program_id(0)
    e = pid % R2
    f = (pid // R2) % R1
    g = pid // (R2 * R1)

    # src index of element g along the repeated dim:
    #   csum[g+1] > g >= csum[g]  =>  src = g - csum[g]
    # (g is a runtime scalar, so a scalar gather index is legal here.)
    g_i = g.to(tl.int64)
    c0 = tl.load(csum_ptr + g_i)
    c1 = tl.load(csum_ptr + g_i + 1)
    s = tl.where(c0 > g_i, g_i - c0, g_i - c1)

    src_off = (s * d1 + g_i) * d2 + f
    dst_off = ((e * R1 + f) * R0 + g_i) * R2

    offs = tl.arange(0, BLK)
    mask = offs < R2
    val = tl.load(x_ptr + src_off + offs, mask=mask)
    val = tl.tan(val)
    tl.store(out_ptr + dst_off + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = self.repeat_interleave_values
        dim = self.repeat_interleave_dim

        # csum[k] = sum of r[:k];  r[k] = csum[k+1] - csum[k].
        r64 = torch.as_tensor(r, dtype=torch.int64, device=x.device).reshape(-1)
        csum = torch.cat([torch.zeros(1, dtype=torch.int64, device=x.device),
                          torch.cumsum(r64, 0)])
        total = int(csum[-1].item())
        csum = csum.contiguous()

        nd = x.dim()
        if nd == 1:
            d0, d1, d2 = 1, 1, x.shape[0]
            R0, R1, R2 = 1, 1, total
            out_shape = (total,)
        elif nd == 2:
            if dim == 0:
                d0, d1, d2 = x.shape[0], x.shape[1], 1
                R0, R1, R2 = total, x.shape[1], 1
                out_shape = (total, x.shape[1])
            else:
                d0, d1, d2 = x.shape[0], x.shape[1], 1
                R0, R1, R2 = x.shape[0], total, 1
                out_shape = (x.shape[0], total)
        else:
            # >=3 dims: collapse everything except the repeated dim.
            d0 = int(torch.prod(torch.tensor(x.shape[:dim]), dtype=torch.int64).item())
            d1 = int(x.shape[dim])
            d2 = int(torch.prod(torch.tensor(x.shape[dim + 1:]), dtype=torch.int64).item())
            R0, R1, R2 = d0, total, d2
            out_shape = (int(torch.prod(torch.tensor(x.shape[:dim]), dtype=torch.int64).item()),
                         total, int(torch.prod(torch.tensor(x.shape[dim + 1:]), dtype=torch.int64).item()))

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLK = max(1, triton.next_power_of_2(R2))
        grid = (R0 * R1 * R2,)
        _repint_tan_kernel[grid](x, out, csum,
                                 d0, d1, d2, R0, R1, R2, BLK=BLK)
        return out
