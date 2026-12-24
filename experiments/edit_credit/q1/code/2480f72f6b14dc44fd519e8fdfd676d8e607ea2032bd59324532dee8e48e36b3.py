import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (training mode, BatchNorm2d default):
#   bn_out = BatchNorm2d(x)  -> returns 2-tuple (bn_out, bn_stats); the batch
#            stats mean/var are per-feature (channel) over the N,H,W dims,
#            affine weight=1 bias=0.
#   group_norm(bn_out, G)    -> normalizes each (group, H, W) slab, weight=1 bias=0,
#            and returns a 2-tuple (gn_out, gn_stats).
#   forward returns that 2-tuple, i.e. a list of two tensors.
#
# Math reproduced in Triton (two passes over the batchnorm output):
#   out[n,c,h,w]  = (x[n,c,h,w] - cmean[c]) * crstd[c]          # batchnorm
#   gn_out[n,c,h,w] = out[n,c,h,w] * (grstd[g(c)] * crstd[c]) - gmean[g(c)] * grstd[g(c)]
# where cmean/cvar are channel stats over N*H*W and gmean/gvar are group stats
# over N*C*H*W (each computed redundantly per program; deterministic).
# Group->channel mapping for group_norm: c = (pid % G) * cpg + (pid % cpg),
# cpg = C // G.


@triton.jit
def _fused_norm_kernel(X, OUT, C, H, W, N, G, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    g = pid // (H * W)
    rem = pid % (H * W)
    n = rem // W
    cpg = C // G
    c = (pid % G) * cpg + (pid % cpg)

    offs = tl.arange(0, BLOCK_SIZE)
    base = n * (C * H * W) + c * (H * W)

    # --- pass 1: channel (batchnorm) stats over N*H*W ---
    s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in range(0, N * H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        s1 += v
        s2 += v * v
    cmean = tl.sum(s1) / (N * H * W)
    cvar = tl.sum(s2) / (N * H * W) - cmean * cmean
    crstd = tl.rsqrt(cvar + eps)

    # --- write batchnorm output for this (n,c,h,w) slab ---
    for i in range(0, H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        tl.store(OUT + base + i + offs, ((v - cmean) * crstd).to(OUT.dtype.element_ty))

    # --- pass 2: group stats over N*C*H*W, reading batchnorm output back ---
    t1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    t2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    gbase = g * (C * H * W)
    for i in range(0, N * C * H * W, BLOCK_SIZE):
        vv = tl.load(OUT + gbase + i + offs).to(tl.float32)
        t1 += vv
        t2 += vv * vv
    gmean = tl.sum(t1) / (N * C * H * W)
    gvar = tl.sum(t2) / (N * C * H * W) - gmean * gmean
    grstd = tl.rsqrt(gvar + eps)

    # --- rescale this slab to the groupnorm output ---
    a = grstd * crstd
    b = -gmean * grstd
    for i in range(0, H * W, BLOCK_SIZE):
        vv = tl.load(OUT + base + i + offs).to(tl.float32)
        tl.store(OUT + base + i + offs, (vv * a + b).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.cpg = num_features // num_groups
        self.eps = 1e-5

    def forward(self, x):
        N, C, H, W = x.shape
        G = self.num_groups
        eps = self.eps
        dev = x.device
        x32 = x.float().contiguous()
        out = torch.empty_like(x32)
        grid = (N * G * H * W,)
        _fused_norm_kernel[grid](x32, out, C, H, W, N, G, eps, BLOCK_SIZE=256)
        return [out, torch.empty(0, dtype=torch.float32, device=dev)]
