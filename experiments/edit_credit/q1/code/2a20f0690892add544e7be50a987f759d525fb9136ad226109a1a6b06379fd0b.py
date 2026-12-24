import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_grid_kernel(
    X, Out,
    B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, TILE: tl.constexpr,
):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    ph = tl.program_id(2)
    pw = tl.program_id(3)
    pk = tl.program_id(4)
    kk = pk * 60 + tl.arange(0, 60)

    ccs = tl.zeros([TILE], tl.float32)
    for cc in range(0, pc + 1):
        v = tl.load(X + (pb * C + cc) * H * W + ph * W + pw)
        ccs = tl.where(cc == pc, v, ccs + v)
    s = tl.sum(ccs)

    gc = kk // (H * W)
    remg = kk % (H * W)
    gh = remg // W
    gw = remg % W
    g = gc.to(tl.float32) + gh.to(tl.float32) + gw.to(tl.float32)
    mask = kk < K
    tl.store(Out + (((pb * C + pc) * H + ph) * W + pw) * K + kk, s + g, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        K = C * H * W
        NB = K // 60
        flat = torch.empty((B, NB * 60), device=x.device, dtype=x.dtype)
        T = triton.next_power_of_2(C)
        grid = (B, C, H, W, NB)
        _cumsum_grid_kernel[grid](x, flat, B, C, H, W, K, T)
        return flat.view(B, C, H, W, NB, 60)
