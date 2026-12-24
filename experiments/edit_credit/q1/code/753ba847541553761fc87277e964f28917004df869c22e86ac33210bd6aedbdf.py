import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        M, G,
                        TILE_M: tl.constexpr,
                        TILE_G: tl.constexpr):
    pid = tl.program_id(0)
    pid_g = pid % G
    pid_m = pid // G
    m0 = pid_m * TILE_M
    g0 = pid_g * TILE_G

    offs_m = m0 + tl.arange(0, TILE_M)
    offs_g = g0 + tl.arange(0, TILE_G)
    mmask = offs_m < M
    gmask = offs_g < G

    idx = tl.load(idx_ptr + offs_m[:, None] * G + offs_g[None, :],
                  mask=mmask[:, None] & gmask[None, :], other=0).to(tl.int64)

    xoffs = idx * M + offs_m[:, None]
    xmask = mmask[:, None] & gmask[None, :]
    val = tl.load(x_ptr + xoffs, mask=xmask, other=0.0) * 2.0

    ooffs = offs_m[:, None] * G + offs_g[None, :]
    tl.store(out_ptr + ooffs, val, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        D = x.dim()
        g = self.gather_dim

        x_t = x.movedim(g, D - 1).contiguous()
        idx_t = indices.movedim(g, D - 1).contiguous()

        G = x_t.shape[-1]
        M = x_t.numel() // G

        x_2d = x_t.reshape(M, G)
        idx_2d = idx_t.reshape(M, G)
        out_2d = torch.empty((M, G), dtype=x.dtype, device=x.device)

        TILE_M = 16
        TILE_G = 16
        grid = (((M + TILE_M - 1) // TILE_M) * ((G + TILE_G - 1) // TILE_G),)
        _mul_gather_kernel[grid](x_2d, idx_2d, out_2d, M, G,
                                 TILE_M=TILE_M, TILE_G=TILE_G)

        out_t = out_2d.reshape(x_t.shape)
        return out_t.movedim(D - 1, g)
