import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       R, C, N,
                       BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    # Tile layout is [n, rows] with rows = flattened (r, c) in the LAST axis.
    # This device's Triton frontend broadcasts the LAST axis as the fast one,
    # so rows live in the last axis and n in the leading axis.
    pid = tl.program_id(0)

    n0 = 0
    r0 = pid * BLOCK_R
    nn = n0 + tl.arange(0, BLOCK_N)
    rr = r0 + tl.arange(0, BLOCK_R)

    nmask = nn < N
    rmask = rr < (R * C)

    base = rr * N
    obase = rr * (2 * N)

    load_mask = nmask[:, None] & rmask[None, :]
    store_mask = nmask[:, None] & rmask[None, :]

    x1 = tl.load(inp1 + base[None, :] + nn[:, None], mask=load_mask, other=0.0)
    x2 = tl.load(inp2 + base[None, :] + nn[:, None], mask=load_mask, other=0.0)

    cs1 = tl.cumsum(x1, axis=0)
    cs2 = tl.cumsum(x2, axis=0)

    tl.store(out + obase[None, :] + nn[:, None], cs1, mask=store_mask)
    tl.store(out + N + obase[None, :] + nn[:, None], cs2, mask=store_mask)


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

        BN = N
        BR = 16
        grid = ((R * C + BR - 1) // BR,)
        _cumsum_cat_kernel[grid](input1, input2, out, R, C, N,
                                 BLOCK_R=BR, BLOCK_N=BN)
        return out
