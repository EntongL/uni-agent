import torch
import torch.nn as nn
import triton
import triton.language as tl


# F.cosine_similarity(x1, x2) with default dim=1 (reduce over channel dim of size C),
# eps=1e-8, then ReLU6. Inputs contiguous (B, C, H, W) float32. Output (B, H, W).
#
# out[b,h,w] = clamp( sum_c x1[b,c,h,w]*x2[b,c,h,w] /
#                     ( sqrt(sum_c x1^2) * sqrt(sum_c x2^2) + eps ), 0, 6 )
#
# Flatten output index o = b*(H*W) + h*W + w.  For channel c the source offset is
#   b*(C*H*W) + c*(H*W) + h*W + w  =  pixel_base + c*(H*W)
# where pixel_base = b*(C*H*W) + h*W + w.


@triton.jit
def _cosre_l6_kernel(X1, X2, OUT,
                     HW, W, C, NPIX,
                     eps,
                     BLOCK_N: tl.constexpr, LOOP_UNROLL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < NPIX

    # decompose flat pixel index
    b = offs // HW
    rem = offs % HW
    h = rem // W
    w = rem % W

    # base address within contiguous (B,C,H,W): b*(C*HW) + h*W + w ; channel stride HW
    CHW = C * HW
    base = b * CHW + h * W + w          # [BLOCK_N]
    chan_off = tl.arange(0, LOOP_UNROLL) * HW   # fixed channel-stride offsets

    # accumulators (vector over pixels)
    dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
    n1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    n2 = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # loop over channels in chunks of LOOP_UNROLL (C may not divide evenly; use tl.where)
    for c0 in tl.range(0, C, LOOP_UNROLL):
        cidx = c0 + tl.arange(0, LOOP_UNROLL)
        cvalid = cidx < C
        # pixel + channel offset: [BLOCK_N, LOOP_UNROLL]
        off2 = base[:, None] + chan_off[None, :]
        mmask = mask[:, None] & cvalid[None, :]
        a = tl.load(X1 + off2, mask=mmask, other=0.0)
        bb = tl.load(X2 + off2, mask=mmask, other=0.0)
        prod = a * bb
        dot += tl.sum(tl.where(cvalid[None, :], prod, 0.0), axis=1)
        n1 += tl.sum(tl.where(cvalid[None, :], a * a, 0.0), axis=1)
        n2 += tl.sum(tl.where(cvalid[None, :], bb * bb, 0.0), axis=1)

    denom = tl.sqrt(n1) * tl.sqrt(n2) + eps
    sim = dot / denom
    x = tl.maximum(tl.minimum(sim, 6.0), 0.0)   # ReLU6

    tl.store(OUT + offs, x, mask=mask)


def _next_pow2(v):
    r = 1
    while r < v:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        # reference: dim=1 reduction. Determine reduction dim robustly from shape
        # but keep exactly the reference behaviour for (B, C, H, W).
        shape = x1.shape
        B = shape[0]
        C = shape[1]
        HW = int(torch.numel(x1)) // (B * C)   # H*W
        # recover W for decomp: last dim
        W = shape[-1]
        NPIX = B * HW

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        out = torch.empty((B, HW // W, W), dtype=x1.dtype, device=x1.device) \
            if len(shape) == 4 else torch.empty((B, HW), dtype=x1.dtype, device=x1.device)
        # keep output shape matching reference (B, H, W)
        out = out.view(shape[0], *shape[2:]) if len(shape) >= 3 else out

        eps = 1e-8

        LOOP_UNROLL = max(1, _next_pow2(C))
        # choose BLOCK_N so grid <= 65535 and reasonable occupancy
        BLOCK_N = 32
        grid0 = triton.cdiv(NPIX, BLOCK_N)
        if grid0 > 65535:
            # grow block to shrink grid
            BLOCK_N = 64
            grid0 = triton.cdiv(NPIX, BLOCK_N)

        _cosre_l6_kernel[(grid0,)](
            x1c, x2c, out,
            HW, W, C, NPIX,
            eps,
            BLOCK_N=BLOCK_N, LOOP_UNROLL=LOOP_UNROLL,
        )
        return out


def get_inputs():
    return [torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)]


def get_init_inputs():
    return []
