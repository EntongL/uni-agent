import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Triton kernels -------------------------------------------------------

@triton.jit
def _bn_reduce_kernel(X, S, SS,
                      B, N, H, Ws, D,
                      sb, sc, sh, sw, sd,
                      BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr):
    # Each program handles one channel c and loops over b, h, w, d to sum / sumsq.
    c = tl.program_id(0)
    offs_w = tl.arange(0, BLOCK_W)
    offs_d = tl.arange(0, BLOCK_D)
    mask_w = offs_w < Ws
    mask_d = offs_d < D
    mask2 = mask_w[:, None] & mask_d[None, :]

    sacc = tl.zeros((BLOCK_W, BLOCK_D), dtype=tl.float32)
    sqacc = tl.zeros((BLOCK_W, BLOCK_D), dtype=tl.float32)
    cbase = c * sc
    for bb in range(0, B):
        base_b = bb * sb + cbase
        for hh in range(0, H):
            base = base_b + hh * sh + offs_w[:, None] * sw + offs_d[None, :] * sd
            xx = tl.load(X + base, mask=mask2, other=0.0).to(tl.float32)
            sacc += xx
            sqacc += xx * xx

    s1 = tl.sum(tl.sum(sacc, 1), 0)
    s2 = tl.sum(tl.sum(sqacc, 1), 0)
    tl.store(S + c, s1)
    tl.store(SS + c, s2)


@triton.jit
def _bn_apply_kernel(X, OUT, GAMMA, BETA,
                     B, N, H, Ws, D,
                     sb, sc, sh, sw, sd,
                     R,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr):
    # OUT[b,c,h,w,d] = X[r0,c,h0,w0,d] * gamma[c] + beta[c]
    # r0=(b-R)%B, h0=(h-R)%H, w0=(w-R)%Ws.  Program = (c, hb, wb), loops over b.
    pid = tl.program_id(0)
    nwt = tl.cdiv(Ws, BLOCK_W)
    nht = tl.cdiv(H, BLOCK_H)
    c = pid // (nht * nwt)
    rem = pid % (nht * nwt)
    hb = rem // nwt
    wb = rem % nwt

    # per-element pre-mod index vectors (no negative offsets anywhere)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs_d = tl.arange(0, BLOCK_D)
    h_out = (hb * BLOCK_H + offs_h) % H
    w_out = (wb * BLOCK_W + offs_w) % Ws
    h_in = (h_out - R) % H
    w_in = (w_out - R) % Ws

    mask3 = (offs_h[:, None, None] < H) & (offs_w[None, :, None] < Ws) & (offs_d[None, None, :] < D)

    gvec = tl.load(GAMMA + c)
    bvec = tl.load(BETA + c)
    cbase = c * sc

    dstsp = h_out[:, None, None] * sh + w_out[None, :, None] * sw + offs_d[None, None, :] * sd
    srcsp = h_in[:, None, None] * sh + w_in[None, :, None] * sw + offs_d[None, None, :] * sd
    for bb in range(0, B):
        r0 = (bb - R) % B
        dst = bb * sb + cbase + dstsp
        src = r0 * sb + cbase + srcsp
        x = tl.load(X + src, mask=mask3, other=0.0).to(tl.float32)
        y = x * gvec + bvec
        tl.store(OUT + dst, y, mask=mask3)


# ---- Model ----------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, N, H, Ws, D = x.shape
        M = B * H * Ws * D
        R = self.roll_amount
        bn = self.batchnorm
        running_mean = bn.running_mean
        running_var = bn.running_var
        weight = bn.weight
        bias = bn.bias
        eps = bn.eps
        momentum = bn.momentum

        # contiguous [B,N,H,W,D] strides
        sd = 1
        sw = D
        sh = Ws * D
        sc = H * Ws * D
        sb = N * H * Ws * D

        # --- Pass 1: per-channel sum / sumsq over rolled tensor (== over x) ---
        S = torch.empty(N, dtype=torch.float32, device=x.device)
        SS = torch.empty(N, dtype=torch.float32, device=x.device)
        BLOCK_W = 16
        BLOCK_D = min(triton.next_power_of_2(D), 16)
        grid_r = (N,)
        _bn_reduce_kernel[grid_r](x, S, SS,
                                  B, N, H, Ws, D,
                                  sb, sc, sh, sw, sd,
                                  BLOCK_W=BLOCK_W, BLOCK_D=BLOCK_D)

        mean = S / M
        var = SS / M - mean * mean
        rstd = torch.rsqrt(var + eps)
        gamma = weight.float() * rstd
        beta = bias.float() - mean * gamma

        # --- Pass 2: normalize with rolled indexing ---
        out = torch.empty_like(x)
        BLOCK_H = 4
        BLOCK_W = 8
        BLOCK_D = min(triton.next_power_of_2(D), 32)
        nht = triton.cdiv(H, BLOCK_H)
        nwt = triton.cdiv(Ws, BLOCK_W)
        grid_a = (N * nht * nwt,)
        _bn_apply_kernel[grid_a](x, out, gamma, beta,
                                 B, N, H, Ws, D,
                                 sb, sc, sh, sw, sd,
                                 R,
                                 BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_D=BLOCK_D)

        # update running stats (matches BN3d)
        if bn.training:
            bn.running_mean = momentum * running_mean + (1.0 - momentum) * mean
            bn.running_var = momentum * running_var + (1.0 - momentum) * var

        return out
