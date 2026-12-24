import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_static(
    x_ptr, out_ptr,
    R: tl.constexpr, C: tl.constexpr,
    rd: tl.constexpr, n: tl.constexpr,
    BR: tl.constexpr, BC: tl.constexpr, BO: tl.constexpr,
):
    # torch.all(torch.repeat_interleave(x, n, dim=rd), dim=rd)
    # Fully static kernel: one vectorized load of the (R, C) input, then a
    # static-shape reduction. No loops -> no BiSheng local-buffer overflow.
    r_off = tl.arange(0, BR)
    c_off = tl.arange(0, BC)
    mask = (r_off < R)[:, None] & (c_off < C)[None, :]
    val = tl.load(x_ptr + r_off[:, None] * C + c_off[None, :], mask=mask, other=0)
    nz = (val != 0).to(tl.int32)

    if rd == 0:
        # out[c] = all_r all_k (x[r, c + k*n] != 0); out length C
        out_c = tl.arange(0, BO)
        acc = tl.full([BO], 1, tl.int32)
        for k in range(n):
            cols = out_c + k * n
            gather = tl.sum(
                tl.where(cols[None, :] == c_off[None, :], nz, 0), axis=1)
            acc = acc & (gather > 0)
        tl.store(out_ptr + out_c, acc.to(tl.int8), mask=out_c < C)
    else:
        # out[r] = all_c all_k (x[r + k*n, c] != 0); out length R
        out_r = tl.arange(0, BO)
        acc = tl.full([BO], 1, tl.int32)
        for k in range(n):
            rows = out_r + k * n
            gather = tl.sum(
                tl.where(rows[:, None] == r_off[:, None], nz, 0), axis=1)
            acc = acc & (gather > 0)
        tl.store(out_ptr + out_r, acc.to(tl.int8), mask=out_r < R)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    @staticmethod
    def _pow2(v):
        p = 1
        while p < v:
            p *= 2
        return p

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        rd = self.reduction_dim
        n = self.repeat_interleave_amount

        # Static-shape fast path (no loops). Keep the load tile small enough
        # for the Ascend local buffer and require pow2 dims for arange.
        if R <= 128 and C <= 128:
            BR = self._pow2(R)
            BC = self._pow2(C)
            out_len = C if rd == 0 else R
            BO = self._pow2(out_len)
            out = torch.empty(out_len, dtype=torch.bool, device=x.device)
            _repeat_all_static[(1,)](
                x, out, R, C, rd, n, BR=BR, BC=BC, BO=BO)
            return out

        # Fallback for shapes the static kernel cannot express.
        y = torch.repeat_interleave(x, n, dim=rd)
        return torch.all(y, dim=rd)
