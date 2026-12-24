import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- kernel 1: per (b,w,h) slab over [C,D] contiguous -> sum/sumsq per c (atomic) ----
@triton.jit
def _bn_reduce_kernel(X, SUM, SUMSQ, B, C, W, H, D,
                      shift,
                      BLOCK_CD: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    NPH = H * D
    h = (pid // (W * D)) % H
    w = (pid // D) % W
    b = pid // (W * D)

    sb = (b - shift) % B
    sw = (w - shift) % W
    sh = (h - shift) % H
    base = sb * (C * W * H * D) + sw * (H * D) + sh * D

    offs = tl.arange(0, BLOCK_CD)
    c = offs // D
    d = offs % D
    dsrc = (d - shift) % D
    ptr = base + c * (W * H * D) + dsrc
    x = tl.load(X + ptr).to(tl.float32)

    s = tl.sum(x)
    sq = tl.sum(x * x)
    tl.atomic_add(SUM + c, s)
    tl.atomic_add(SUMSQ + c, sq)


# ---- kernel 2: affine normalize + store (fixed 256 grid, loop tiles) ----
@triton.jit
def _bn_apply_kernel(X, Y, SUM, SUMSQ, GAMMA, BETA, RUN_MEAN, RUN_VAR,
                     B, C, W, H, D,
                     n_elem, eps, running_momentum, shift,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)

    # global batch stats (BN3d groups over dims 0,2,3,4; feature C excluded)
    inv_n_g = (1.0 / (B * H * W * D)).to(tl.float32)
    gmean = tl.sum(tl.load(SUM)) * inv_n_g
    gvar = tl.maximum(tl.sum(tl.load(SUMSQ)) * inv_n_g - gmean * gmean, 0.0)
    gm_new = (1.0 - running_momentum) * gmean + running_momentum * tl.load(RUN_MEAN).to(tl.float32)
    gv_new = (1.0 - running_momentum) * gvar + running_momentum * tl.load(RUN_VAR).to(tl.float32)
    tl.store(RUN_MEAN, gm_new)
    tl.store(RUN_VAR, gv_new)

    inv_n = (1.0 / (B * W * H * D)).to(tl.float32)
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
        x = tl.load(X + bsrc * (C * W * H * D) + c * (W * H * D) + wsrc * (H * D) +
                    hsrc * D + dsrc, mask=mask, other=0.0).to(tl.float32)

        mu = tl.load(SUM + c, mask=mask, other=0.0) * inv_n
        var = tl.maximum(tl.load(SUMSQ + c, mask=mask, other=0.0) * inv_n - mu * mu, 1e-12)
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
        SUM = torch.zeros(C, dtype=torch.float32, device=dev)
        SUMSQ = torch.zeros(C, dtype=torch.float32, device=dev)
        y = torch.empty((B, C, W, H, D), dtype=x32.dtype, device=dev)

        n_elem = B * C * W * H * D

        BLOCK_CD = triton.next_power_of_2(C * D)
        BLOCK_D = D
        grid1 = (B * W * H,)
        _bn_reduce_kernel[(grid1)](
            x32, SUM, SUMSQ, B, C, W, H, D, shift,
            BLOCK_CD=BLOCK_CD, BLOCK_D=BLOCK_D,
        )

        BLOCK = 1024
        nprog = min(256, triton.cdiv(n_elem, BLOCK))
        _bn_apply_kernel[(nprog,)](
            x32, y, SUM, SUMSQ, gamma, beta, run_mean, run_var,
            B, C, W, H, D, n_elem, eps, momentum, shift, BLOCK=BLOCK,
        )

        with torch.no_grad():
            self.running_mean.copy_(run_mean)
            self.running_var.copy_(run_var)
        return y
