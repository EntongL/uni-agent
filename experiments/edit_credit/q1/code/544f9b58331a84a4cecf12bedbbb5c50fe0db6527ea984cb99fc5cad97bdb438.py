import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       R, C, N,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r0 = pid_r * BLOCK_R
    c0 = pid_c * BLOCK_C

    rr = r0 + tl.arange(0, BLOCK_R)
    cc = c0 + tl.arange(0, BLOCK_C)
    rr_mask = rr < R
    cc_mask = cc < C

    base1 = inp1 + rr[:, None] * (C * N) + cc[None, :] * N
    base2 = inp2 + rr[:, None] * (C * N) + cc[None, :] * N
    outbase = out + rr[:, None] * (C * (2 * N)) + cc[None, :] * (2 * N)

    for n0 in range(0, N, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        nm = nn < N
        mask1 = rr_mask[:, None] & cc_mask[None, :] & nm[None, :]
        mask2 = rr_mask[:, None] & cc_mask[None, :] & nm[None, :]

        x1 = tl.load(base1 + nn[None, :], mask=mask1, other=0.0)
        x2 = tl.load(base2 + nn[None, :], mask=mask2, other=0.0)

        cs1 = tl.cumsum(x1, axis=1)
        cs2 = tl.cumsum(x2, axis=1)

        o1 = outbase + nn[None, :]
        o2 = outbase + N + nn[None, :]
        om1 = rr_mask[:, None] & cc_mask[None, :] & nm[None, :]
        om2 = rr_mask[:, None] & cc_mask[None, :] & nm[None, :]
        tl.store(o1, cs1, mask=om1)
        tl.store(o2, cs2, mask=om2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.num_features = num_features

    def forward(self, input1, input2):
        shp = input1.shape
        if len(shp) == 3:
            R, C, N = shp[0], shp[1], shp[2]
        else:
            R = shp[0]
            C = 1
            N = shp[1]

        out = torch.empty((R, C, 2 * N), device=input1.device, dtype=input1.dtype)

        BR = 4
        BC = 4
        BN = 64
        grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
        _cumsum_cat_kernel[grid](input1, input2, out, R, C, N,
                                 BLOCK_R=BR, BLOCK_C=BC, BLOCK_N=BN)
        return out
