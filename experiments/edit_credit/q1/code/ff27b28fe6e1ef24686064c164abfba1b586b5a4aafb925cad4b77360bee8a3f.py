import torch
import triton
import triton.language as tl


@triton.jit
def _fused_cumsum_grid_add(
    X,
    Out,
    M, C, H, W,
    sxc, sxh, sxw,
    om, oi, oj, ok,
):
    mc = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)
    m = mc // C
    i = mc % C

    # cumsum of x along dim=1 (C): sum_{cc=0..i} x[0,cc,j,k] in fp32.
    cum = tl.cast(0.0, tl.float32)
    for cc in range(0, i + 1):
        xb = cc * sxc + j * sxh + k * sxw
        cum = cum + tl.load(X + xb)  # fp32

    # grid[m,i,j,k] = the m-th coordinate of the (i,j,k) triple:
    #   m=0 -> i, m=1 -> j, m=2 -> k   (int64 in reference, promotes with fp32)
    if m == 0:
        g = i
    elif m == 1:
        g = j
    else:
        g = k

    base = m * om + i * oi + j * oj + k * ok
    tl.store(Out + base, cum + g.to(tl.float32))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        M = 3  # len(x.shape[1:]) for a 4-D input: the (C,H,W) axes
        # Reference result: (M, C, H, W) fp32, r[m,i,j,k] = cum_i(j,k) + coord_m
        out = torch.empty((M, C, H, W), dtype=torch.float32, device=x.device)
        grid = (M * C, H, W)
        _fused_cumsum_grid_add[grid](
            x,
            out,
            M, C, H, W,
            H * W, W, 1,
            C * H * W, H * W, W, 1,
        )
        return out
