import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Triton kernels -------------------------------------------------------

@triton.jit
def _bn_reduce_kernel(X, S, SS,
                      N, H, Ws, D,
                      sb, sc, sh, sw, sd,
                      HWD,
                      BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr):
    # Each program handles one (b, c-tile); accumulate sum / sumsq over all (h,w,d).
    pid = tl.program_id(0)
    nb = tl.cdiv(N, BLOCK_C)
    b = pid // nb
    cb = (pid % nb) * BLOCK_C
    offs_c = cb + tl.arange(0, BLOCK_C)
    offs_w = tl.arange(0, BLOCK_W)
    offs_d = tl.arange(0, BLOCK_D)
    mask_c = offs_c < N
    mask_w = offs_w < Ws
    mask_d = offs_d < D
    mask3 = mask_c[:, None, None] & mask_w[None, :, None] & mask_d[None, None, :]

    sacc = tl.zeros((BLOCK_C, BLOCK_W, BLOCK_D), dtype=tl.float32)
    sqacc = tl.zeros((BLOCK_C, BLOCK_W, BLOCK_D), dtype=tl.float32)
    base_b = b * sb
    for hh in range(0, H):
        base = base_b + offs_c[:, None, None] * sc + hh * sh + offs_w[None, :, None] * sw + offs_d[None, None, :] * sd
        xx = tl.load(X + base, mask=mask3, other=0.0).to(tl.float32)
        sacc += xx
        sqacc += xx * xx

    s1 = tl.sum(tl.sum(sacc, 2), 1)
    s2 = tl.sum(tl.sum(sqacc, 2), 1)
    tl.store(S + offs_c, s1, mask=mask_c)
    tl.store(SS + offs_c, s2, mask=mask_c)


@triton.jit
def _bn_apply_kernel(X, OUT, GAMMA, BETA,
                     B, N, H, Ws, D,
                     sb, sc, sh, sw, sd,
                     R,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_D: tl.constexpr):
    # OUT[b,c,h,w,d] = X[r0,c,h0,w0,d] * gamma[c] + beta[c]
    # r0=(b-R)%B, h0=(h-R)%H, w0=(w-R)%Ws
    pid = tl.program_id(0)
    nwb = tl.cdiv(Ws, BLOCK_W)
    nht = tl.cdiv(H, BLOCK_H)
    per_b = N * nht * nwb
    b = pid // per_b
    rem = pid % per_b
    cb = rem // (nht * nwb)
    hb = (rem % (nht * nwb)) // nwb
    wb = rem % nwb
    c = cb

    r0 = (b - R) % B
    h0 = (hb * BLOCK_H - R) % H
    w0 = (wb * BLOCK_W - R) % Ws

    offs_h = h0 + tl.arange(0, BLOCK_H)
    offs_w = w0 + tl.arange(0, BLOCK_W)
    offs_d = tl.arange(0, BLOCK_D)
    mask3 = (offs_h[:, None, None] < H) & (offs_w[None, :, None] < Ws) & (offs_d[None, None, :] < D)

    gamma = tl.load(GAMMA + c)
    beta = tl.load(BETA + c)

    shp = offs_h[:, None, None] * sh + offs_w[None, :, None] * sw + offs_d[None, None, :] * sd
    src = r0 * sb + c * sc + shp
    dst = b * sb + c * sc + shp
    x = tl.load(X + src, mask=mask3, other=0.0).to(tl.float32)
    y = x * gamma + beta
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
        BLOCK_C = 8
        BLOCK_W = 16
        BLOCK_D = min(triton.next_power_of_2(D), 16)
        nb = triton.cdiv(N, BLOCK_C)
        grid_r = (B * nb,)
        _bn_reduce_kernel[grid_r](x, S, SS,
                                  N, H, Ws, D,
                                  sb, sc, sh, sw, sd,
                                  H * Ws * D,
                                  BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W, BLOCK_D=BLOCK_D)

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
        grid_a = (B * N * nht * nwt,)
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
