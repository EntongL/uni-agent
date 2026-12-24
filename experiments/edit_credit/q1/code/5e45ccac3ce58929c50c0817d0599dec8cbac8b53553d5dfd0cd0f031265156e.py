import torch
import triton
import triton.language as tl


@triton.jit
def _fused_cumsum_grid_add(
    X,
    G,
    Out,
    B, C, H, W,
    sxb, sxc, sxh, sxw,
    sgh, sgw,
    o0, o1, o2, o3, o4,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hw = tl.program_id(2)
    w = hw % W
    h = hw // W

    xb = b * sxb + c * sxc + h * sxh + w * sxw
    g0 = h * sgh + w
    g1 = H * sgh + h * sgw + w

    cum = tl.zeros((1,), tl.float64)
    for cc in range(0, c + 1):
        xb_cc = b * sxb + cc * sxc + h * sxh + w * sxw
        cum += tl.load(X + xb_cc).to(tl.float64)

    g0f = tl.load(G + g0).to(tl.float64)
    g1f = tl.load(G + g1).to(tl.float64)

    base = b * o0 + c * o1 + h * o3 + w * o4
    out0 = cum + g0f
    out1 = cum + g1f
    tl.store(Out + base + 0 * o2, out0)
    tl.store(Out + base + 1 * o2, out1)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        xf = x.contiguous().float()
        out = torch.empty((B, C, 2, H, W), dtype=torch.float64, device=x.device)
        grid = (C * H * W,)
        _fused_cumsum_grid_add[grid](
            xf,
            x,
            out,
            B, C, H, W,
            C * H * W, H * W, W, 1,
            W, 1,
            C * 2 * H * W, 2 * H * W, H * W, W, 1,
        )
        return out
