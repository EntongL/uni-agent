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
# One elementwise Triton kernel does all math.  Channel index c == grid axis 1,
# so the per-channel slope w[c] needs no per-element integer divide.  Flat
# address of element in plane (n, c) at slab offset p is ((n*C + c)*HW + p).


@triton.jit
def _where_prelu_kernel(xp, op, wp, HW32, TILE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)
    Cd = tl.num_programs(1)                       # channel count C (runtime value)
    plane = pid_n * Cd + pid_c
    base = plane.to(tl.int32) * HW32              # HW*N*C <= 2**31 keeps addr safe
    off = pid_t * TILE + tl.arange(0, TILE)
    m = off < HW32
    addr = base + off

    xv = tl.load(xp + addr, mask=m)
    wc = tl.load(wp + pid_c)                      # scalar slope for channel pid_c

    pos = xv > 0
    # reference exactly: out = where(pos, x, max(0,x)+w*min(0,x)); for x<=0 -> w*x
    res = tl.where(pos, xv, xv * wc)
    tl.store(op + addr, res, mask=m)


_TILE = 2048


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.prelu = nn.PReLU(num_parameters=int(num_parameters), init=slope)

    def forward(self, x):
        shp = x.shape
        N = int(shp[0]); C = int(shp[1]); H = int(shp[2]); W = int(shp[3])
        HW = H * W
        tpp = (HW + _TILE - 1) // _TILE
        out = torch.empty_like(x)
        xc = x.reshape(N, C, HW)                  # contiguous (N,C,H,W) -> (N,C,HW)
        oc = out.reshape(N, C, HW)
        wk = self.prelu.weight                     # (C,) float32, matches x dtype
        _where_prelu_kernel[(N, C, tpp)](xc, oc, wk, HW, TILE=_TILE)
        return out


def get_init_inputs():
    return [3, 0.25]


if __name__ == "__main__":
    torch.manual_seed(0)
    from torch.nn import PReLU
    for trial in range(3):
        nnm = ModelNew(3, 0.25)
        pr = PReLU(num_parameters=3, init=0.25)
        xs = torch.randn(16, 3, 256, 256)
        y_new = nnm(xs)
        y_ref = torch.where(xs > 0, xs, pr(xs))
        d = (y_new - y_ref).abs().max().item()
        assert d < 1e-6, d
        print("trial", trial, "maxdiff", d, "shape", tuple(y_new.shape), y_new.dtype)
    print("OK")
