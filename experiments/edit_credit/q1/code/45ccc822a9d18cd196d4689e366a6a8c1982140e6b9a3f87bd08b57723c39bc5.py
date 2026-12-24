import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       R, C, N,
                       BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)

    c0 = pid_c * BLOCK_R
    r0 = pid_r * BLOCK_R
    rc0 = r0 * C + c0
    or0 = r0 * (C * (2 * N)) + c0 * (2 * N)

    rr = r0 + tl.arange(0, BLOCK_R)
    cc = c0 + tl.arange(0, BLOCK_R)
    rmask = rr < R
    cmask = cc < C
    rc_mask = rmask & cmask

    for n0 in range(0, N, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        nmask = nn < N
        load_mask = rc_mask[:, None] & nmask[None, :]

        base = inp1 + rc0[:, None] * N
        base2 = inp2 + rc0[:, None] * N
        obase = out + or0[:, None]

        x1 = tl.load(base + nn[None, :], mask=load_mask, other=0.0)
        x2 = tl.load(base2 + nn[None, :], mask=load_mask, other=0.0)

        cs1 = tl.cumsum(x1, axis=1)
        cs2 = tl.cumsum(x2, axis=1)

        st_mask = rc_mask[:, None] & nmask[None, :]
        tl.store(obase + nn[None, :], cs1, mask=st_mask)
        tl.store(obase + N + nn[None, :], cs2, mask=st_mask)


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

        BR = 16
        BN = 128
        grid = (triton.cdiv(C, BR), triton.cdiv(R, BR))
        _cumsum_cat_kernel[grid](input1, input2, out, R, C, N,
                                 BLOCK_R=BR, BLOCK_N=BN)
        return out
