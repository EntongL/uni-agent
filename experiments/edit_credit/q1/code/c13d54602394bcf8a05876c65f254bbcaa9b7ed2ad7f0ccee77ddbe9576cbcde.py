import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel2(
    X, Y,
    B, C, L, OL,
    ks, st, pd,
    BO: tl.constexpr,
):
    bo = tl.program_id(0)
    cb = tl.program_id(1)

    offs_o = tl.arange(0, BO)
    mrow = offs_o < OL

    i0 = offs_o * st - pd                 # right-edge index (== o*st - pd)
    halfk = ks // 2
    win_s = i0 - halfk                    # window start (may be negative)
    wsl = tl.maximum(0, win_s)
    cwin = tl.minimum(ks, L - win_s) - wsl  # valid count per row

    p = win_s[:, None] + tl.arange(0, ks)[None, :]
    mcol = tl.arange(0, ks)[None, :] < cwin[:, None]
    m = mrow[:, None] & mcol
    pp = tl.minimum(tl.maximum(p, 0), L - 1)

    base = (bo * C + cb) * L
    x = tl.load(X + base[:, None] + pp, mask=m, other=0.0)
    rs = tl.math.rsqrt(tl.abs(x) + 1e-5)
    rs = tl.where(m, rs, 0.0)
    sm = tl.sum(rs, 1)
    vals = sm * (1.0 / cwin.to(tl.float32))

    obase = (bo * C + cb) * OL
    tl.store(Y + obase + offs_o, vals, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.ks = int(kernel_size)
        self.st = int(stride)
        self.pd = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        OL = (L - 2 * self.pd + self.ks - self.st) // self.st + 1
        out = torch.empty((B, C, OL), device=x.device, dtype=x.dtype)

        BO = 64
        grid = (B, C)
        _rsqrt_avgpool1d_kernel2[grid](
            x, out, B, C, L, OL,
            self.ks, self.st, self.pd,
            BO=BO,
        )
        return out


def get_inputs():
    return [torch.randn(128, 32, 128)]


def get_init_inputs():
    return [3, 2, 1]
