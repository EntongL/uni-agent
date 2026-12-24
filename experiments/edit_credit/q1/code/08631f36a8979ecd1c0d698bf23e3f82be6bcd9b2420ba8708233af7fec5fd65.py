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
    offs_l = l0 + tl.arange(0, TILE_L)      # global output positions
    m_oc = offs_c < C
    m_ol = offs_l < LO
    m_out = m_oc[:, None] & m_ol[None, :]

    # count_include_pad=True AvgPool1d: divisor == ksz (constant); out-of-bounds / pad k contribute 0.
    # input window for output o: o*st - pad + k, k in [0, ksz)
    KMAX: tl.constexpr = 8
    offs_k = tl.arange(0, KMAX)
    base = offs_l[None, :] * st - pad          # [1, TILE_L]
    in_pos = base + offs_k[:, None]            # [KMAX, TILE_L]
    k_valid = offs_k < ksz                       # [KMAX]
    pos_valid = (in_pos >= 0) & (in_pos < L) & k_valid[:, None]   # [KMAX, TILE_L]
    in_pos_c = tl.where(in_pos < 0, 0, in_pos)
    in_pos_c = tl.where(in_pos_c >= L, L - 1, in_pos_c)

    # load [KMAX, TILE_C, TILE_L]; invalid -> 0
    m_load = m_oc[None, :, None] & pos_valid[:, None, :]
    xp = Xp + (n * C + offs_c[None, :, None]) * L + in_pos_c[:, None, :]
    xv = tl.load(xp, mask=m_load, other=0.0)
    yv = tl.rsqrt(tl.abs(xv) + 1e-5)
    # zero the padded / out-of-bounds k-slots BEFORE reducing (their load other=0 would else add rsqrt(1e-5))
    yv = tl.where(m_load, yv, 0.0)

    s = tl.sum(yv, 0)                           # [TILE_C, TILE_L]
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
