import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        R, G, T,
                        TILE_R: tl.constexpr,
                        TILE_T: tl.constexpr):
    # After movedim(gather_dim -> last): x_t/idx_t/out_t are contiguous.
    # x_t   : (R, G, T)  x_t[r, g, t]   at (r*G + g)*T + t
    # idx_t : (R, 1, T)  idx_t[r, t]    at r*T + t
    # out_t : (R, G, T)  out_t[r, g, t] at (r*G + g)*T + t
    # out_t[r, g, t] = 2 * x_t[r, idx_t[r, t], t]
    pid = tl.program_id(0)
    pid_t = pid % ((T + TILE_T - 1) // TILE_T)
    pid_r = pid // ((T + TILE_T - 1) // TILE_T)
    r0 = pid_r * TILE_R
    t0 = pid_t * TILE_T

    offs_r = r0 + tl.arange(0, TILE_R)
    offs_t = t0 + tl.arange(0, TILE_T)
    rmask = offs_r < R
    tmask = offs_t < T
    rtmask = rmask[:, None] & tmask[None, :]

    # Broadcast the (R, T) index tile to (R, T, G); gather along the G axis.
    idx = tl.load(idx_ptr + offs_r[:, None] * T + offs_t[None, :],
                  mask=rtmask, other=0).to(tl.int64)
    idx3 = idx[:, :, None]
    offs_g = tl.arange(0, G)[None, None, :]
    xmask = rmask[:, None, None] & tmask[None, :, None]
    xoffs = (offs_r[:, None, None] * G + idx3) * T + offs_t[None, :, None]
    val = tl.load(x_ptr + xoffs, mask=xmask, other=0.0) * 2.0

    ooffs = (offs_r[:, None, None] * G + offs_g) * T + offs_t[None, :, None]
    tl.store(out_ptr + ooffs, val, mask=xmask)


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

        G = x_t.shape[-1]              # gather dim size
        T = 1
        for s in x_t.shape[:-1][1:]:   # broadcast tail dims
            T *= s
        R = x_t.numel() // (G * T)     # index outer dims

        x3 = x_t.reshape(R, G, T)
        idx2 = idx_t.reshape(R, T)
        out3 = torch.empty((R, G, T), dtype=x.dtype, device=x.device)

        TILE_R = 16
        TILE_T = 16
        grid = (((R + TILE_R - 1) // TILE_R) * ((T + TILE_T - 1) // TILE_T),)
        _mul_gather_kernel[grid](x3, idx2, out3, R, G, T,
                                 TILE_R=TILE_R, TILE_T=TILE_T)

        # Reconstruct the true output layout (same shape as torch.gather result).
        out_t = out3.reshape(x_t.shape)
        return out_t.movedim(D - 1, g)
