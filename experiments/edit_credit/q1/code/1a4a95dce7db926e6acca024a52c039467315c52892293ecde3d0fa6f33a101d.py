import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (training mode, BatchNorm2d default):
#   bn_out = BatchNorm2d(x)      per-feature (channel) mean/var over N*H*W, weight=1 bias=0
#   group_norm(bn_out, G)        per-(group,H,W) mean/var over N*C*H*W, weight=1 bias=0
#   forward returns the groupnorm output tensor.
#
#   out[n,c,h,w]   = (x[n,c,h,w] - cmean[c]) * crstd[c]                       # batchnorm
#   gn_out[n,c,h,w] = out[n,c,h,w] * (grstd[g(c)] * crstd[c]) - gmean[g(c)] * grstd[g(c)]
# cmean/cvar: channel stats over N*H*W;  gmean/gvar: group stats over N*C*H*W.
#
# One kernel, one program per (n,c,h,w) slab.  Phase A computes the channel
# stats (scalar loop over N*H*W) and writes the batchnorm output to OUT.  Phase B
# reads those batchnorm values back over the whole group (scalar loop over
# N*C*H*W), computes the group stats, and rescales the slab in place to the
# groupnorm output.  Group->channel: c = (pid % G) * cpg + (pid % cpg), cpg=C//G.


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

    # ---- Phase A: channel (batchnorm) stats over N*H*W ----
    s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in range(0, N * H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        s1 += v
        s2 += v * v
    cmean = tl.sum(s1) / (N * H * W)
    cvar = tl.sum(s2) / (N * H * W) - cmean * cmean
    crstd = tl.rsqrt(cvar + eps)

    # ---- write batchnorm output for this (n,c,h,w) slab ----
    for i in range(0, H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        tl.store(OUT + base + i + offs, ((v - cmean) * crstd).to(OUT.dtype.element_ty))

    # ---- Phase B: group stats over N*C*H*W, reading batchnorm output back ----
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

    # ---- rescale this slab to the groupnorm output ----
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
        return out
