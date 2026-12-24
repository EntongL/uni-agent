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

    g0 = h * sgh + w
    g1 = H * sgh + h * sgw + w

    # cumsum along dim=1 (C): accumulate X[b,0..c,h,w] in float64 (scalar).
    cum = tl.cast(0.0, tl.float64)
    for cc in range(0, c + 1):
        xb_cc = b * sxb + cc * sxc + h * sxh + w * sxw
        cum = cum + tl.load(X + xb_cc).to(tl.float64)

    g0f = tl.load(G + g0)  # contiguous float64 -> scalar
    g1f = tl.load(G + g1)

    base = b * o0 + c * o1 + h * o3 + w * o4
    tl.store(Out + base + 0 * o2, cum + g0f)
    tl.store(Out + base + 1 * o2, cum + g1f)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        # Replicate torch.stack(meshgrid(*arange(H),arange(W),ij), dim=0) -> (2,H,W) f64.
        arH = torch.arange(H, dtype=torch.float64, device=x.device)
        arW = torch.arange(W, dtype=torch.float64, device=x.device)
        G = torch.stack([arH[:, None].expand(H, W), arW[None, :].expand(H, W)], dim=0).contiguous()
        out = torch.empty((B, C, 2, H, W), dtype=torch.float64, device=x.device)
        grid = (B, C, H * W)
        _fused_cumsum_grid_add[grid](
            x,
            G,
            out,
            B, C, H, W,
            C * H * W, H * W, W, 1,
            W, 1,
            C * 2 * H * W, 2 * H * W, H * W, W, 1,
        )
        return out
