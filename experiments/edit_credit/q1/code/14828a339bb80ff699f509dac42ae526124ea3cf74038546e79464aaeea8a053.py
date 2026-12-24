import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        M, G, R,
                        TILE_M: tl.constexpr,
                        TILE_G: tl.constexpr):
    # x_f  : (M, G)  x_f[m, g]   at m*G + g
    # idx_f: (R, G)  idx_f[r, g] at r*G + g
    # out_f: (M, G)  out_f[m, g] at m*G + g
    # out_f[m, g] = 2 * x_f[m // R, idx_f[m // R, g]]   (broadcast over outer dims)
    pid = tl.program_id(0)
    pid_g = pid % G
    pid_m = pid // G
    m0 = pid_m * TILE_M
    g0 = pid_g * TILE_G

    offs_m = m0 + tl.arange(0, TILE_M)
    offs_g = g0 + tl.arange(0, TILE_G)
    mmask = offs_m < M
    gmask = offs_g < G
    omask = mmask[:, None] & gmask[None, :]

    # Clamp the in-tile row so the index load is never out of range, then mask.
    cm = tl.minimum(offs_m, M - 1)
    base = m0 // R  # r = m // R is constant across this contiguous tile
    idx = tl.load(idx_ptr + (base + cm[:, None]) * G + offs_g[None, :],
                  mask=omask, other=0).to(tl.int64)

    # row-major flat index into x_f: (m // R) * R + idx  ==  m - (m % R) + idx
    xoffs = (base + cm[:, None]) * R + idx
    val = tl.load(x_ptr + xoffs, mask=omask, other=0.0) * 2.0

    ooffs = (base + cm[:, None]) * G + offs_g[None, :]
    tl.store(out_ptr + ooffs, val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        g = self.gather_dim
        D = x.dim()

        # Move the gather axis to the last dim (contiguous -> free view).
        x_t = x.movedim(g, D - 1).contiguous()
        idx_t = indices.movedim(g, D - 1).contiguous()

        # Flatten the (broadcast) tail dims into G, the index outer dims into R.
        G = x_t.shape[-1]
        R = idx_t.numel() // G
        M = x_t.numel() // G

        x_f = x_t.reshape(M, G)
        idx_f = idx_t.reshape(R, G)
        out_f = torch.empty((M, G), dtype=x.dtype, device=x.device)

        TILE_M = 16
        TILE_G = 16
        grid = (((M + TILE_M - 1) // TILE_M) * ((G + TILE_G - 1) // TILE_G),)
        _mul_gather_kernel[grid](x_f, idx_f, out_f, M, G, R,
                                 TILE_M=TILE_M, TILE_G=TILE_G)

        # Reconstruct the true output layout (same shape as torch.gather result).
        out_t = out_f.reshape(x_t.shape)
        return out_t.movedim(D - 1, g)
