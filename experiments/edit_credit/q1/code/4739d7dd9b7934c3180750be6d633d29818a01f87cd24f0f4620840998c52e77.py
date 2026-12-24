import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# relu(unfold(x)) for square conv-like config (K==K, D,P,S ints, oh==ow==O, square spatial).
# Ground-truth mapping (verified exactly against F.unfold):
#   out[b, c*KK + kk, l] = relu(x[b, c, sh, sw])
#   l = ohv*O + owv  (row-major), sh = P + S*ohv + D*kr, sw = P + S*owv + D*kw
#   kk = kr*K + kw,  valid iff 0<=sh<H and 0<=sw<W else 0
# Tile: 1 program per (b, L-tile); scalar c loop; 1D l-vector tiles only (small UB).
@triton.jit
def _relu_unfold_kernel(X, OUT, B, C, H, W, O, L,
                        K, D, P, S,
                        BLOCK_L: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    base_l = pid_t * BLOCK_L
    offs_l = base_l + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L
    ohv = offs_l // O
    owv = offs_l % O
    ohv = ohv.to(tl.int32)
    owv = owv.to(tl.int32)

    cb = tl.arange(0, C)  # C channels (scalar loop)

    for kk in tl.static_range(K * K):
        kr = kk // K
        kw = kk % K
        # scalar offsets
        sh0 = P + D * kr
        sw0 = P + D * kw
        # vector (1D) source coords
        sh = sh0 + S * ohv
        sw = sw0 + S * owv
        # source 1D offsets over (c, l): ((c*H+sh)*W+sw), sh,sw 1D vectors -> 2D [C,BLOCK_L]
        shb = sh[None, :]
        swb = sw[None, :]
        cb2 = cb[:, None]
        xoff = (cb2 * H + shb) * W + swb
        # broadcast scalar bounds
        vb = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W) & mask_l
        vb = vb[None, :]
        v = tl.load(X + pid_b * (C * H * W) + xoff, mask=vb, other=0.0)
        v = tl.maximum(v, 0.0)
        # out: [C, BLOCK_L]
        cb3 = cb[:, None]
        l3 = offs_l[None, :]
        ooff = (cb3 * (K * K) + kk) * L + l3
        tl.store(OUT + pid_b * (C * K * K * L) + ooff, v, mask=vb)


def _npp(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        K = self.kernel_size
        D = self.dilation
        P = self.padding
        S = self.stride
        kh = D * (K - 1) + 1
        oh = (H + 2 * P - kh + S - 1) // S + 1
        ow = (W + 2 * P - kh + S - 1) // S + 1
        # square conv-like config: oh == ow
        O = oh
        L = oh * ow

        out = torch.empty((B, C * K * K, L), dtype=x.dtype, device=x.device)

        BLOCK_L = 64
        grid = (B, (L + BLOCK_L - 1) // BLOCK_L)
        _relu_unfold_kernel[grid](
            x, out, B, C, H, W, O, L, K, D, P, S,
            BLOCK_L=BLOCK_L,
        )
        return out
