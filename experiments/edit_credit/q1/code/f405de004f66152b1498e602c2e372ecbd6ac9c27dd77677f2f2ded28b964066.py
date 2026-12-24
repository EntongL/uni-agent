import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        L, R, G,
                        TILE_R: tl.constexpr):
    pid = tl.program_id(0)
    pid_r = pid % R
    l = pid // R
    r = pid_r

    offs_r = r * TILE_R + tl.arange(0, TILE_R)
    mask = offs_r < R
    g = tl.load(idx_ptr + (l * R + offs_r) * G, mask=mask, other=0).to(tl.int64)

    # x[l, g, r] contiguous last two dims (R, G)
    offs = ((l * R + g) * G + offs_r)[:, None]
    xmask = mask[:, None]
    val = tl.load(x_ptr + offs, mask=xmask, other=0.0) * 2.0

    # out[l, r, g] contiguous last two dims (R, G)
    o2d = (l * R + offs_r)[:, None] * G + tl.arange(0, G)[None, :]
    omask = mask[:, None]
    tl.store(out_ptr + o2d, val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        D = x.dim()
        g = self.gather_dim
        L = 1
        for i in range(g):
            L *= x.shape[i]
        G = x.shape[g]
        R = 1
        for i in range(g + 1, D):
            R *= x.shape[i]

        x_c = x.reshape(L, R, G).contiguous()
        idx_c = indices.reshape(L, R, G).contiguous()
        out_c = torch.empty((L, R, G), dtype=x.dtype, device=x.device)

        TILE_R = 8
        grid = (L * ((R + TILE_R - 1) // TILE_R),)
        _mul_gather_kernel[grid](x_c, idx_c, out_c, L, R, G, TILE_R=TILE_R)

        out_shape = list(x.shape)
        out_shape[g] = R
        return out_c.reshape(out_shape)
