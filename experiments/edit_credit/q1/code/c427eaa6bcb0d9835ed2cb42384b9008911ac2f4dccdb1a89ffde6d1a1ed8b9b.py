import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(Xp, Outp, L, LO, C, N,
                            ksz, st, pad,
                            TILE_C: tl.constexpr, TILE_L: tl.constexpr):
    # grid: (N*C, cdiv(LO, TILE_L)) ; each program handles TILE_C=1 channel row
    # We launch over (n, c) rows and tile over output length.
    pid_nc = tl.program_id(0)   # n*C + c
    pid_l = tl.program_id(1)

    c = pid_nc % C
    n = pid_nc // C
    l0 = pid_l * TILE_L

    offs_l = l0 + tl.arange(0, TILE_L)          # output positions o
    m_ol = offs_l < LO

    base = (n * C + c) * L                       # start of this channel row in x
    obase = (n * C + c) * LO                     # start of this channel row in out

    # accumulate over kernel taps j = 0..ksz-1
    acc = tl.zeros((TILE_L,), dtype=Xp.dtype.element_ty)
    for j in tl.range(0, ksz):
        p = offs_l * st - pad + j               # input index for tap j
        m = m_ol & (p >= 0) & (p < L)
        pc = tl.where(p < 0, 0, p)
        pc = tl.where(pc >= L, L - 1, pc)
        v = tl.load(Xp + base + pc, mask=m, other=0.0)
        y = tl.where(m, tl.rsqrt(tl.abs(v) + 1e-5), 0.0)
        acc += y

    avg = acc / ksz
    tl.store(Outp + obase + offs_l, avg, mask=m_ol)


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

        TILE_L = 32
        l_tiles = triton.cdiv(LO, TILE_L)
        grid = (N * C, l_tiles)
        _rsqrt_avgpool1d_kernel[grid](
            x, out, L, LO, C, N, ksz, st, pad, TILE_L=TILE_L
        )
        return out
