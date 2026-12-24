import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(Xp, Outp, L, LO, C,
                            ksz, st, pad,
                            KC: tl.constexpr, TILE_C: tl.constexpr, TILE_L: tl.constexpr):
    pid_o = tl.program_id(0)   # n*C + c_tile
    pid_l = tl.program_id(1)   # L tile
    n = pid_o // C
    ct = pid_o % C
    c0 = ct * TILE_C
    l0 = pid_l * TILE_L

    offs_c = c0 + tl.arange(0, TILE_C)
    offs_l = l0 + tl.arange(0, TILE_L)
    offs_k = tl.arange(0, KC)

    m_oc = offs_c < C
    m_ol = offs_l < LO
    m_out = m_oc[:, None] & m_ol[None, :]

    # input positions for each (k, out_pos): base + (out_idx)*st + k
    base_in = l0 * st - pad
    rel_out = offs_l - l0            # [TILE_L]
    in_pos = base_in + rel_out[None, :] * st + offs_k[:, None]  # [KC, TILE_L]
    k_valid = offs_k < ksz            # [KC]
    pos_valid = (in_pos >= 0) & (in_pos < L) & k_valid[:, None]  # [KC, TILE_L]
    in_pos_c = tl.where(in_pos < 0, 0, in_pos)
    in_pos_c = tl.where(in_pos_c >= L, L - 1, in_pos_c)

    m_ic = m_oc  # [TILE_C]
    m_load = m_ic[None, :, None] & pos_valid[:, None, :]  # [KC, TILE_C, TILE_L]

    # load as [KC, TILE_C, TILE_L]
    xp = Xp + (n * C + offs_c[None, :, None]) * L + in_pos_c[:, None, :]
    xv = tl.load(xp, mask=m_load, other=0.0)
    yv = tl.rsqrt(tl.abs(xv) + 1e-5)

    # valid count per (c, out_pos) over k
    pv3 = m_ic[None, :, None] & pos_valid[:, None, :]  # [KC, TILE_C, TILE_L]
    cnt = tl.sum(pv3.to(yv.dtype), 0)  # [TILE_C, TILE_L]
    cnt = tl.where(cnt == 0, 1, cnt)

    s = tl.sum(yv, 0)  # [TILE_C, TILE_L]
    avg = s / cnt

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

        TILE_C = 16
        TILE_L = 64
        # KC: power-of-two >= ksz
        KC = 1
        while KC < ksz:
            KC *= 2
        c_tiles = triton.cdiv(C, TILE_C)
        l_tiles = triton.cdiv(LO, TILE_L)
        grid = (N * c_tiles, l_tiles)
        _rsqrt_avgpool1d_kernel[grid](
            x, out, L, LO, C, ksz, st, pad, KC, TILE_C, TILE_L
        )
        return out
