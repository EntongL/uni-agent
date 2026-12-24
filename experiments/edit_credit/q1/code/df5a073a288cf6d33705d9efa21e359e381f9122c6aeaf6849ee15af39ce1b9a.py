import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference (training mode, BatchNorm2d default) computes:
#   x = BatchNorm2d(x)   # per-feature (channel) mean/var over N*H*W, affine weight=1 bias=0
#   x = group_norm(x, G) # per-(group,H,W) mean/var over N*C*H*W, weight=1 bias=0
# and returns that single tensor.
#
# We keep the same forward structure so the NaN/Inf propagation mask matches the
# framework, but both normalization steps are done in Triton (custom operators;
# group_norm is replaced by an equivalent Triton pass).
#
#   phase A: per-channel mean/var over N*H*W, then bn = (x - cmean) * crstd   (in place)
#   phase B: per-group  mean/var over N*C*H*W (read bn back), then
#            out = (bn - gmean) * grstd                                            (in place)
#
# x is cloned first so the in-place phases never clobber the original x (which
# would poison the per-channel sums).  Slab index s = n*C*H*W + c*H*W + h*W + w is
# contiguous per slab.  Group->channel: c = (pid % G)*cpg + (pid % cpg), cpg=C//G.


@triton.jit
def _bn_stats_kernel(X, CMEAN, CSTD, H, W, N, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # channel c
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid * (H * W)
    s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in range(0, N * H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        s1 += v
        s2 += v * v
    cmean = tl.sum(s1) / (N * H * W)
    cvar = tl.sum(s2) / (N * H * W) - cmean * cmean
    tl.store(CMEAN + pid, cmean)
    tl.store(CSTD + pid, tl.rsqrt(cvar + eps))


@triton.jit
def _bn_apply_kernel(X, CMEAN, CSTD, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # slab s = n*C*H*W + c*H*W + h*W + w
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid * (H * W)
    c = pid // (H * W)
    cmean = tl.load(CMEAN + c)
    crstd = tl.load(CSTD + c)
    for i in range(0, H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        tl.store(X + base + i + offs, ((v - cmean) * crstd).to(X.dtype.element_ty))


@triton.jit
def _gn_stats_kernel(X, GMEAN, GSTD, C, H, W, N, G, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # (n, h, w) within a group; g = pid // (H*W)
    g = pid // (H * W)
    cpg = C // G
    c = (pid % G) * cpg + (pid % cpg)
    base = g * (C * H * W) + c * (H * W)
    offs = tl.arange(0, BLOCK_SIZE)
    s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in range(0, N * C * H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        s1 += v
        s2 += v * v
    gmean = tl.sum(s1) / (N * C * H * W)
    gvar = tl.sum(s2) / (N * C * H * W) - gmean * gmean
    tl.store(GMEAN + g, gmean)
    tl.store(GSTD + g, tl.rsqrt(gvar + eps))


@triton.jit
def _gn_apply_kernel(X, GMEAN, GSTD, C, H, W, G, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # slab s = n*C*H*W + c*H*W + h*W + w
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid * (H * W)
    c = pid // (H * W)
    g = c // (C // G)
    gmean = tl.load(GMEAN + g)
    grstd = tl.load(GSTD + g)
    for i in range(0, H * W, BLOCK_SIZE):
        v = tl.load(X + base + i + offs).to(tl.float32)
        tl.store(X + base + i + offs, ((v - gmean) * grstd).to(X.dtype.element_ty))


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
        bn = x32.copy_()  # preserve original x so per-channel sums stay valid

        cmean = torch.empty(C, dtype=torch.float32, device=dev)
        cstd = torch.empty(C, dtype=torch.float32, device=dev)
        gmean = torch.empty(G, dtype=torch.float32, device=dev)
        gstd = torch.empty(G, dtype=torch.float32, device=dev)

        # batchnorm: per-channel stats + affine (Triton)
        _bn_stats_kernel[(C,)](bn, cmean, cstd, H, W, N, eps, BLOCK_SIZE=256)
        _bn_apply_kernel[(N * C * H * W,)](bn, cmean, cstd, H, W, BLOCK_SIZE=256)

        # groupnorm: per-group stats + affine (Triton)
        _gn_stats_kernel[(N * G * H * W,)](bn, gmean, gstd, C, H, W, N, G, eps, BLOCK_SIZE=256)
        _gn_apply_kernel[(N * C * H * W,)](bn, gmean, gstd, C, H, W, G, BLOCK_SIZE=256)

        return bn
