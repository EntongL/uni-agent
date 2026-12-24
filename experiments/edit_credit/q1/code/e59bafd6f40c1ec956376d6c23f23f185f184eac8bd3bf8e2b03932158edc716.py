import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(x_ptr, idx_ptr, out_ptr,
                   C, H, W, NF,
                   BW: tl.constexpr):
    # torch.gather(x, 2, indices): x:(N,C,H,W), idx:(N,C,NF,W)
    # out[n,c,i,w] = x[n,c, idx[n,c,i,w], w]; stored NCHW as g[n,c,w,i]
    n = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)
    offs_i = tl.arange(0, BW)
    base_idx = ((n * C + c) * NF + w) * H + offs_i      # idx[n,c,:,w] contiguous
    base_out = ((n * C + c) * W + w) * NF
    idx = tl.load(idx_ptr + base_idx)
    vals = tl.load(x_ptr + ((n * C + c) * H + idx) * W + w)   # strided by W
    tl.store(out_ptr + base_out + offs_i, vals)


@triton.jit
def _adaptive_pool_kernel(g_ptr, out_ptr,
                          C, W, NF, Ho, Wo,
                          BW: tl.constexpr):
    # g stored NCHW as (N,C,W,NF); pool to out:(N,C,Ho,Wo)
    # out[n,c,ph,pw] = mean_{dh,dw} g[n,c, pw*(W//Wo)+dw, ph*(NF//Ho)+dh]
    n = tl.program_id(0)
    c = tl.program_id(1)
    p = tl.program_id(2)
    ph = p // Wo
    pw = p % Wo
    hstep = NF // Ho
    wstep = W // Wo
    base = ((n * C + c) * W + pw * wstep) * NF + ph * hstep
    acc = tl.load(g_ptr + base + tl.arange(0, BW))
    avg = tl.sum(acc) / BW
    out_off = (n * C + c) * Ho * Wo + ph * Wo + pw
    tl.store(out_ptr + out_off, avg)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        N, C, H, W = x.shape
        NF = indices.shape[2]
        Ho, Wo = self.pool_output_size
        dev = x.device

        gathered = torch.empty((N, C, W, NF), device=dev, dtype=x.dtype)
        _gather_kernel[(N, C, W)](x, indices, gathered, C, H, W, NF, BW=NF)

        out = torch.empty((N, C, Ho, Wo), device=dev, dtype=x.dtype)
        _adaptive_pool_kernel[(N, C, Ho * Wo)](gathered, out, C, W, NF, Ho, Wo,
                                               BW=(W // Wo) * (NF // Ho))
        return out
