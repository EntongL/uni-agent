import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (episode):  Model(num_parameters, slope)
#     self.prelu = nn.PReLU(num_parameters, init=slope)
#     forward(x):  return torch.where(x > 0, x, self.prelu(x))
#
# nn.PReLU weight shape == (num_parameters == C) broadcasts over the CHANNEL dim
# (dim 1) of contiguous x shaped (N, C, H, W) as weight.view(1, C, 1, 1):
#     prelu(x) = max(0, x) + w[c] * min(0, x)
#     out      = where(x > 0, x, prelu(x))
#
# Elementwise Triton kernel.  Channel c == grid axis 1, so the per-channel slope
# w[c] is a single scalar per program (no per-element integer divide).  Flat
# address of slab offset p in plane (n, c) is ((n*C + c)*HW + p).  Two variants:
# maskless (HW % TILE == 0, this episode) and masked generic fallback.


@triton.jit
def _wp_relu_full(xp, op, wp, HW32, TILE: tl.constexpr):
    # HW is an exact multiple of TILE -> every lane valid, drop predicates.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)
    Cd = tl.num_programs(1)
    plane = pid_n * Cd + pid_c
    base = (plane * HW32).to(tl.int32)
    off = pid_t * TILE + tl.arange(0, TILE)
    addr = base + off
    xv = tl.load(xp + addr)
    wc = tl.load(wp + pid_c)
    res = tl.where(xv > 0, xv, xv * wc)
    tl.store(op + addr, res)


@triton.jit
def _wp_relu_masked(xp, op, wp, HW32, TILE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)
    Cd = tl.num_programs(1)
    plane = pid_n * Cd + pid_c
    base = (plane * HW32).to(tl.int32)
    off = pid_t * TILE + tl.arange(0, TILE)
    m = off < HW32
    addr = base + off
    xv = tl.load(xp + addr, mask=m)
    wc = tl.load(wp + pid_c)
    res = tl.where(xv > 0, xv, xv * wc)
    tl.store(op + addr, res, mask=m)


_TILE = 4096
_NW = 8


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.prelu = nn.PReLU(num_parameters=int(num_parameters), init=slope)

    def forward(self, x):
        shp = x.shape
        N = int(shp[0]); C = int(shp[1]); H = int(shp[2]); W = int(shp[3])
        HW = H * W
        TILE = _TILE if (HW % _TILE == 0) else _smallest_pow2_le(HW)
        tpp = (HW + TILE - 1) // TILE
        out = torch.empty_like(x)
        xc = x.reshape(N, C, HW)                  # contiguous (N,C,H,W) -> (N,C,HW)
        oc = out.reshape(N, C, HW)
        wk = self.prelu.weight                     # (C,) float32, matches x dtype
        kern = _wp_relu_full if (HW % TILE == 0) else _wp_relu_masked
        kern[(N, C, tpp)](xc, oc, wk, HW, TILE=TILE, num_warps=_NW)
        return out


def _smallest_pow2_le(n):
    t = 1
    while t * 2 <= n and t * 2 <= 65536:
        t *= 2
    return t


def get_init_inputs():
    return [3, 0.25]


if __name__ == "__main__":
    torch.manual_seed(0)
    from torch.nn import PReLU
    for NP in (3, 5, 7):
        nnm = ModelNew(NP, 0.3)
        pr = PReLU(num_parameters=NP, init=0.3)
        pr.load_state_dict(nnm.prelu.state_dict())   # share identical slopes
        xs = torch.randn(4, NP, 128, 129)            # non-divisible HW too
        y_new = nnm(xs)
        y_ref = torch.where(xs > 0, xs, pr(xs))
        d = (y_new - y_ref).abs().max().item()
        assert d < 1e-6, (NP, d)
    nnm = ModelNew(3, 0.25); pr = PReLU(num_parameters=3, init=0.25)
    pr.load_state_dict(nnm.prelu.state_dict())
    xs = torch.randn(16, 3, 256, 256)
    print("maxdiff", (nnm(xs) - torch.where(xs > 0, xs, pr(xs))).abs().max().item())
    print("OK")
