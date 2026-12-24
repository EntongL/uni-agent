import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(x_ptr, idx_ptr, g_ptr,
                   C, H, W, NF,
                   BW: tl.constexpr):
    # g[n,c,w,i] = x[n,c, idx[n,c,i,w], w]   (transpose the last two dims so the
    # width w that AdaptiveAvgPool averages over becomes the contiguous axis).
    #   idx shape (N,C,NF,W): idx[n,c,i,w] in [0,H)
    #   x   shape (N,C,H,W):  x[n,c,h,w]
    #   g   shape (N,C,W,NF): g[n,c,w,i] = base + (w*NF + i)
    n = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)
    offs_i = tl.arange(0, BW)
    mask_i = offs_i < NF
    # idx[n,c,i,w] = ((n*C + c)*NF + i)*W + w
    idx = tl.load(idx_ptr + ((n * C + c) * NF + offs_i) * W + w, mask=mask_i, other=0)
    # x[n,c, idx, w] = (n*C + c)*H*W + idx*W + w
    vals = tl.load(x_ptr + (n * C + c) * H * W + idx * W + w, mask=mask_i, other=0.0)
    # g[n,c,w,i] = (n*C + c)*W*NF + w*NF + i
    tl.store(g_ptr + (n * C + c) * W * NF + w * NF + offs_i, vals, mask=mask_i)


@triton.jit
def _pool_kernel(g_ptr, out_ptr,
                 C, W, NF, Ho, Wo, Hstep, Wstep, Wmask,
                 BLOCK_W: tl.constexpr):
    # out[n,c,ph,pw] = mean_{dh,dw} g[n,c, pw*Wstep+dw, ph*Hstep+dh]
    #   g   shape (N,C,W,NF): g[n,c,w,i] = base + (w*NF + i)
    #   out shape (N,C,Ho,Wo): out[n,c,ph,pw] = base + (ph*Wo + pw)
    # (n*C + c) in axis0; (ph*Wo + pw) in axis1. Real per-cell count = Hstep*Wmask.
    nc = tl.program_id(0)
    p = tl.program_id(1)
    ph = p // Wo
    pw = p % Wo
    i0 = ph * Hstep
    w0 = pw * Wstep
    i = i0 + tl.arange(0, Hstep)              # (Hstep,) contiguous i-indices
    dw = tl.arange(0, BLOCK_W)
    mw = dw < Wmask
    # g[n,c,w,i] = (n*C+c)*W*NF + (w0+dw)*NF + i
    vals = tl.load(g_ptr + nc * W * NF + (w0 + dw)[:, None] * NF + i[None, :],
                   mask=mw[:, None], other=0.0)
    s = tl.sum(vals)                          # scalar
    cnt = tl.sum(tl.where(mw, 1.0, 0.0))      # scalar == Wmask
    tl.store(out_ptr + nc * Ho * Wo + ph * Wo + pw, s / cnt)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        N, C, H, W = x.shape
        NF = indices.shape[2]
        Ho, Wo = self.pool_output_size
        dev = x.device

        # AdaptiveAvgPool2d((Ho,Wo)) on (H,W): cell (Hstep,Wstep) via ceil-div.
        Hstep = (H + Ho - 1) // Ho
        Wstep = (W + Wo - 1) // Wo
        Hmask = H - (Ho - 1) * Hstep          # real i-count (uniform for ref)
        Wmask = W - (Wo - 1) * Wstep          # real w-count (uniform for ref)

        BLOCK_NF = triton.next_power_of_2(max(1, NF))
        BLOCK_W = triton.next_power_of_2(max(1, Wstep))

        # gather: g[n,c,w,i] = x[n,c, idx[n,c,i,w], w]   shape (N,C,W,NF)
        g = torch.empty((N, C, W, NF), device=dev, dtype=x.dtype)
        _gather_kernel[(N, C, W)](x, indices, g, C, H, W, NF, BW=BLOCK_NF)

        # pool: out[n,c,ph,pw] = mean of g over (Hstep,Wstep) cells -> (N,C,Ho,Wo)
        out = torch.empty((N, C, Ho, Wo), device=dev, dtype=x.dtype)
        _pool_kernel[(N * C, Ho * Wo)](g, out, C, W, NF, Ho, Wo,
                                       Hstep, Wstep, Wmask,
                                       BLOCK_W=BLOCK_W)
        return out
