import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- kernel 1: read rolled x, per-feature sum / sumsq over B,W,H,D (atomic) ----
@triton.jit
def _bn_reduce_kernel(X, SUM, SUMSQ, B, C, W, H, D, sB, sC, sW, sH, sD,
                      sSum, sSumSq,
                      shift,
                      BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_C
    hw0 = tl.program_id(2) * BLOCK_HW

    # read source coords from rolled dest coords
    src_b = (b - shift) % B
    src_w = (hw0 + tl.arange(0, BLOCK_HW) - shift) % W
    src_h = (hw0 + tl.arange(0, BLOCK_HW) // W - shift) % H
    cs = c0 + tl.arange(0, BLOCK_C)

    x = tl.load(X + src_b * sB + cs[:, None] * sC + src_w[None, :] * sW +
                src_h[None, :] * sH + tl.arange(0, D)[None, None, :]).to(tl.float32)
    x = tl.reshape(x, (BLOCK_C, BLOCK_HW * D))
    csf = (cs % C).to(tl.int64)
    s = tl.sum(x, 1)
    sq = tl.sum(x * x, 1)
    tl.atomic_add(SUM + csf * sSum, s)
    tl.atomic_add(SUMSQ + csf * sSumSq, sq)


# ---- kernel 2: affine normalize + store (fixed 256 grid, loop tiles) ----
@triton.jit
def _bn_apply_kernel(X, Y, SUM, SUMSQ, GAMMA, BETA, RUN_MEAN, RUN_VAR,
                     B, C, W, H, D,
                     sB, sC, sW, sH, sD,
                     sSum, sSumSq,
                     n_elem,
                     eps, running_momentum,
                      shift,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)

    # global batch stats (BN3d: group over spatial C,H,W,D; dims 0,2,3,4)
    inv_n_g = (1.0 / (B * H * W * D)).to(tl.float32)
    sum_all = tl.load(SUM)
    sq_all = tl.load(SUMSQ)
    gmean = tl.sum(sum_all) * inv_n_g
    gvar = tl.maximum(tl.sum(sq_all) * inv_n_g - gmean * gmean, 0.0)
    gm_new = (1.0 - running_momentum) * gmean + running_momentum * tl.load(RUN_MEAN).to(tl.float32)
    gv_new = (1.0 - running_momentum) * gvar + running_momentum * tl.load(RUN_VAR).to(tl.float32)
    tl.store(RUN_MEAN, gm_new)
    tl.store(RUN_VAR, gv_new)

    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    for _ in range(0, tl.cdiv(n_elem - base, NPROG * BLOCK)):
        mask = offs < n_elem
        d = offs % D
        c3 = offs // D
        h = c3 % H
        c2 = c3 // H
        w = c2 % W
        c1 = c2 // W
        b = c1 % B
        c = c1 // B

        dsrc = (d - shift) % D
        hsrc = (h - shift) % H
        wsrc = (w - shift) % W
        bsrc = (b - shift) % B
        x = tl.load(X + bsrc * sB + c * sC + wsrc * sW + hsrc * sH + dsrc * sD,
                    mask=mask, other=0.0).to(tl.float32)

        inv_n = (1.0 / (B * W * H * D)).to(tl.float32)
        mu = tl.load(SUM + c * sSum, mask=mask, other=0.0) * inv_n
        var = tl.maximum(tl.load(SUMSQ + c * sSumSq, mask=mask, other=0.0) * inv_n - mu * mu, 1e-12)
        invstd = 1.0 / tl.sqrt(var + eps)

        gam = tl.load(GAMMA + c, mask=mask, other=1.0).to(tl.float32)
        bet = tl.load(BETA + c, mask=mask, other=0.0).to(tl.float32)
        y = x * invstd * gam + (bet - mu * invstd)
        tl.store(Y + offs, y, mask=mask)
        offs += NPROG * BLOCK


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.shift = shift_amount
        self.register_buffer("gamma", torch.ones(num_features, dtype=torch.float32))
        self.register_buffer("beta", torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("running_mean", torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(num_features, dtype=torch.float32))
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x):
        dev = x.device
        B, C, W, H, D = x.shape
        shift = self.shift
        eps = self.eps
        momentum = self.momentum

        gamma = self.gamma.to(dev, torch.float32)
        beta = self.beta.to(dev, torch.float32)
        run_mean = self.running_mean.to(dev, torch.float32)
        run_var = self.running_var.to(dev, torch.float32)

        x32 = x.contiguous().to(torch.float32)
        xb, xc, xw, xh, xd = x32.stride()

        s_sum = 256 * C + 1
        s_sumsq = 256 * C + 1
        SUM = torch.zeros(256 * C, dtype=torch.float32, device=dev)
        SUMSQ = torch.zeros(256 * C, dtype=torch.float32, device=dev)

        y = torch.empty((B, C, W, H, D), dtype=x32.dtype, device=dev)

        n_elem = B * C * W * H * D
        BLOCK = 1024

        BLOCK_C = 8
        BLOCK_HW = 64
        grid1 = (B, C // BLOCK_C, W * H // BLOCK_HW)
        _bn_reduce_kernel[(grid1)](
            x32, SUM, SUMSQ, B, C, W, H, D, xb, xc, xw, xh, xd, s_sum, s_sumsq,
            shift, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )

        nprog = min(256, triton.cdiv(n_elem, BLOCK))
        _bn_apply_kernel[(nprog,)](
            x32, y, SUM, SUMSQ, gamma, beta, run_mean, run_var,
            B, C, W, H, D, xb, xc, xw, xh, xd, s_sum, s_sumsq,
            n_elem, eps, momentum, shift, BLOCK=BLOCK,
        )

        # update module running stats in place to keep buffers as buffers (train mode)
        with torch.no_grad():
            self.running_mean.copy_(run_mean)
            self.running_var.copy_(run_var)
        return y
