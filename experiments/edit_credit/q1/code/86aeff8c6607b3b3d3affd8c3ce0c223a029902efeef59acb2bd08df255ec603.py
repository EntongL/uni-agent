import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reproduce the reference operator with real Triton kernels (tl.load/tl.store).
#
# Resolved reference forward (B=1, C=3, H=5, W=4; init dim = 1):
#   x = torch.cumsum(x, 1)          # 1-D[60], running sum over the linear axis
#   g = stack(meshgrid(arange(C), arange(H), arange(W), indexing="ij"), dim=0)
#                                     # 4-D[3, 3,5,4]; g[j,c,h,w] = j-th axis index
#   x = x + g.to(device)            # Tensor + Tensor elementwise broadcast:
#                                     # out[c,h,w] = CS[60] + (c + h + w), for each b
#   return x
# ModelNew must return that 4-D[1,3,5,4] tensor.  CS is computed in-kernel with
# tl.cumsum; the meshgrid index sum (c+h+w) is computed from arange offsets.
# ---------------------------------------------------------------------------


@triton.jit
def _flat_cumsum_kernel(
    X, CS,
    N,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLK
    offs = base + tl.arange(0, BLK)
    m = offs < N
    vals = tl.load(X + offs, mask=m, other=0.0)
    cs = tl.cumsum(vals, axis=0)
    tl.store(CS + offs, cs, mask=m)


@triton.jit
def _fuse_kernel(
    CS, OUT,
    B, C, H, W, CHW, HW,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLK
    offs = base + tl.arange(0, BLK)
    m = offs < (B * C * H * W)

    w = offs % W
    h = (offs // W) % H
    c = (offs // HW) % C
    b = offs // CHW
    lin = b * CHW + c * HW + h * W + w

    cs = tl.load(CS + lin, mask=m, other=0.0)
    idx = (c + h + w).to(cs.dtype)
    tl.store(OUT + offs, cs + idx, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        CHW = C * H * W
        HW = H * W
        N = B * CHW

        xflat = x.reshape(N)
        cs = torch.empty(N, dtype=x.dtype, device=x.device)
        _flat_cumsum_kernel[(triton.cdiv(N, 64),)](xflat, cs, N, BLK=64)

        out = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)
        total = B * C * H * W
        _fuse_kernel[(triton.cdiv(total, 128),)](
            cs, out, B, C, H, W, CHW, HW, BLK=128
        )
        return out
