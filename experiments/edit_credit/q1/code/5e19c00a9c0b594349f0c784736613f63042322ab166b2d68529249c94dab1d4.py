import torch
import triton
import triton.language as tl


# Reference op:  x, _ = torch.max(x, dim=1, keepdim=True);  return torch.log2(x)
# for x of shape [N, C, H, W] (64, 128, 512, 1024) -> per-(n,i) max over the
# channel axis, broadcast back to C, then log2.
#
# Canonical formulation: 3D tile [BLOCK_N, BLOCK_C, BLOCK_W] per program
# (axis0=n, axis1=c, axis2=w). Reduce over the channel axis (axis 1) -> per-(n,i)
# max [BLOCK_N, BLOCK_W]; broadcast back over the channel axis to [BLOCK_N,
# BLOCK_C, BLOCK_W]; log2; masked contiguous [n,c,w] store.
# grid = (cdiv(N,BN), cdiv(C,BC), cdiv(W,BW)) = (1, 2, 64) = 128 CTAs (<= 65535).
# Tile ~64*64*16*4 = 256 KB/CTA (within the BiSheng ~196 KB-class UB budget).


@triton.jit
def _max_log2_kernel(X, OUT, N, C, W,
                     BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_w = tl.program_id(2)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (n[:, None, None] < N) & (c[None, :, None] < C) & (w[None, None, :] < W)

    xptr = X + (n[:, None, None] * C + c[None, :, None]) * W + w[None, None, :]
    x = tl.load(xptr, mask=mask, other=float("-inf"))

    # reduce over the channel axis (axis 1) -> per-(n,i) max, shape [BLOCK_N, BLOCK_W]
    m = tl.max(x, axis=1)
    m = tl.maximum(m, 1e-30)
    r = tl.log2(m)

    # broadcast r [BLOCK_N, BLOCK_W] back over the channel axis -> [BLOCK_N, BLOCK_C, BLOCK_W]
    r3 = r[:, None, :] + tl.zeros((BLOCK_N, BLOCK_C, BLOCK_W), dtype=r.dtype)
    optr = OUT + (n[:, None, None] * C + c[None, :, None]) * W + w[None, None, :]
    tl.store(optr, r3, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        BLOCK_N = 64
        BLOCK_C = 64
        BLOCK_W = 16
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C), triton.cdiv(W, BLOCK_W))
        _max_log2_kernel[grid](x, out, N, C, W,
                               BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        return out
