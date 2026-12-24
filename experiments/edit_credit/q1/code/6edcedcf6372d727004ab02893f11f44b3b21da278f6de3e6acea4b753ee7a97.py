import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_grid_kernel(
    X, Out,
    B, C, H, W,
    TILE,
):
    pid = tl.program_id(0)
    b = pid // (C * H * W)
    rem = pid % (C * H * W)
    c = rem // (H * W)
    rem2 = rem % (H * W)
    h = rem2 // W
    w = rem2 % W

    base = (b * C + c) * H * W + h * W + w
    K = C * H * W

    # inclusive cumsum over channel axis for this (b,h,w)
    ccs = tl.zeros([TILE], tl.float32)
    for cc in range(0, c + 1):
        v = tl.load(X + (b * C + cc) * H * W + h * W + w)
        ccs = tl.where(cc == c, v, ccs + v)
    s = tl.sum(ccs)

    ks = tl.arange(0, TILE)
    kk = ks % K
    gc = kk // (H * W)
    remg = kk % (H * W)
    gh = remg // W
    gw = remg % W
    g = gc.to(tl.float32) + gh.to(tl.float32) + gw.to(tl.float32)
    mask = ks < K
    tl.store(Out + pid * K + ks, s + g, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, H, W, C * H * W), device=x.device, dtype=x.dtype)
        K = C * H * W
        T = triton.next_power_of_2(max(1, K))
        grid = (B * C * H * W,)
        _cumsum_grid_kernel[grid](x, out, B, C, H, W, T)
        return out
