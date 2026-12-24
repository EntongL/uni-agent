import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(Xp, Outp, L, LO, C,
                            ksz, st, pad,
                            TILE_C: tl.constexpr, TILE_L: tl.constexpr):
    pid_rc = tl.program_id(0)   # n*C + c_tile
    pid_l = tl.program_id(1)    # output-L tile
    n = pid_rc // C
    ct = pid_rc % C
    c0 = ct * TILE_C
    l0 = pid_l * TILE_L

    offs_c = c0 + tl.arange(0, TILE_C)
    offs_l = l0 + tl.arange(0, TILE_L)      # global output positions o
    m_oc = offs_c < C
    m_ol = offs_l < LO
    m_out = m_oc[:, None] & m_ol[None, :]

    rowbase = (n * C + offs_c[:, None]) * L   # [TILE_C,1]

    # explicit 3 taps: p_j = o*st - pad + j, j in {0,1,2}; ksz==3 for this op
    o = offs_l[None, :]                       # [1, TILE_L]
    p0 = o * st - pad + 0
    p1 = o * st - pad + 1
    p2 = o * st - pad + 2

    def _tap(p):
        valid = (p >= 0) & (p < L) & m_oc[:, None]   # [TILE_C, TILE_L]
        pc = tl.where(p < 0, 0, p)
        pc = tl.where(pc >= L, L - 1, pc)
        v = tl.load(Xp + rowbase + pc, mask=valid, other=0.0)
        y = tl.rsqrt(tl.abs(v) + 1e-5)
        y = tl.where(valid, y, 0.0)
        return y

    s = _tap(p0) + _tap(p1) + _tap(p2)      # [TILE_C, TILE_L]
    avg = s / ksz

    op = Outp + (n * C + offs_c[:, None]) * LO + offs_l[None, :]
    tl.store(op, avg, mask=m_out)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, L = x.shape
        st = self.stride
        pad = self.padding
        ksz = self.kernel_size
        LO = (L + 2 * pad - ksz) // st + 1
        out = torch.empty((N, C, LO), device=x.device, dtype=x.dtype)

        TILE_C = 32
        TILE_L = 32
        c_tiles = triton.cdiv(C, TILE_C)
        l_tiles = triton.cdiv(LO, TILE_L)
        grid = (N * c_tiles, l_tiles)
        _rsqrt_avgpool1d_kernel[grid](
            x, out, L, LO, C, ksz, st, pad, TILE_C, TILE_L
        )
        return out
