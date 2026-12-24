import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _flip_sig_k(xp, yp, M0, L, R, B: tl.constexpr, T: tl.constexpr, E: tl.constexpr,
                EB: tl.constexpr, TB: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, R)
    e0 = pid * EB + tl.arange(0, EB)
    t0 = tl.program_id(1) * TB + tl.arange(0, TB)
    b0 = tl.program_id(2) + tl.arange(0, 1)
    b = b0[:, None, None] + tl.arange(0, 1)[None, :, None] + r[None, None, :]
    t = t0[None, :, None] + r[None, None, :]
    e = e0[None, None, :] + r[None, None, :]
    m = M0 - e - 1
    l2 = b * T + t
    ld = l2 + L
    src_ld = (m * E) * L + l2
    lm = (r[None, None, :] < E) & (t < T)[None, :, None] & (e < E)[None, None, :] & (b < B)[:, None, None]
    x = tl.load(xp + src_ld, mask=lm, other=0.0)
    y = 1.0 / (1.0 + libdevice.exp(-x.to(tl.float32)))
    tl.store(yp + ld, y, mask=lm)


def _npow2(n):
    return 1 << (n - 1).bit_length()


def _choose(E, T):
    EB = min(_npow2(E), E)
    TB = min(_npow2(T), T)
    return TB, EB


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        M, B, T, E = x.shape
        xg = x.view(M * B, T * E)
        y = torch.empty((M, B, T, E), dtype=x.dtype, device=dev)
        yg = y.view(M * B, T * E)
        M0 = xg.stride(0)
        L = yg.stride(0)
        TB, EB = _choose(E, T)
        R = EB * T
        _flip_sig_k[(M, (T + TB - 1) // TB, B)](xg, yg, M0, L, R, B, T, E, EB=EB, TB=TB, num_warps=4)
        return y


if __name__ == "__main__":
    print("TB,EB", _choose(32, 32))
    print("OK")
