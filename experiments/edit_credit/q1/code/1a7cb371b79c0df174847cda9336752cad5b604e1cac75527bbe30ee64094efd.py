import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_affine_kernel(
    y_ptr, mu_ptr, rstd_ptr, gamma_ptr, beta_ptr,
    S, G,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)

    Sg = S // G
    base = y_ptr + n * S + g * Sg
    wbase = g * Sg
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, Sg, BLOCK_SIZE):
        idx = start + offs
        m = idx < Sg
        v = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        mu = tl.load(mu_ptr + n * G + g)
        rstd = tl.load(rstd_ptr + n * G + g)
        gam = tl.load(gamma_ptr + wbase + idx, mask=m, other=1.0).to(tl.float32)
        bet = tl.load(beta_ptr + wbase + idx, mask=m, other=0.0).to(tl.float32)
        yn = (v - mu) * rstd * gam + bet
        tl.store(base + idx, yn, mask=m)


@triton.jit
def _ln_affine_kernel(
    y_ptr, mu_ptr, rstd_ptr, gamma_ptr, beta_ptr,
    S,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    base = y_ptr + n * S
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, S, BLOCK_SIZE):
        idx = start + offs
        m = idx < S
        v = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        mu = tl.load(mu_ptr + n)
        rstd = tl.load(rstd_ptr + n)
        gam = tl.load(gamma_ptr + idx, mask=m, other=1.0).to(tl.float32)
        bet = tl.load(beta_ptr + idx, mask=m, other=0.0).to(tl.float32)
        yn = (v - mu) * rstd * gam + bet
        tl.store(base + idx, yn, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.G = num_groups
        self.eps = eps
        self.S2 = int(self.layer_norm.weight.numel())

    def forward(self, x):
        N, C, H, W = x.shape
        G = self.G
        S = C * H * W            # per-sample flattened size (GroupNorm output)
        S2 = C * H * W           # LayerNorm over the full per-sample tensor
        x = x.contiguous()
        dev = x.device
        f32 = torch.float32

        # GroupNorm statistics (match nn.GroupNorm: unbiased=False, eps inside rstd)
        xv = x.to(f32).permute(0, 2, 3, 1).reshape(N, G, S // G)
        gmean = xv.mean(dim=2)
        gvar = xv.var(dim=2, unbiased=False)
        grstd = (gvar + self.eps).rsqrt()

        gbuf = xv.reshape(N, S)
        _gn_affine_kernel[(N, G)](
            gbuf, gmean, grstd,
            self.group_norm.weight.contiguous(), self.group_norm.bias.contiguous(),
            S, G, BLOCK_SIZE=128,
        )

        # LayerNorm statistics (match nn.LayerNorm: unbiased=False, eps inside rstd)
        l2 = gbuf.to(f32).reshape(N, S2)
        lmean = l2.mean(dim=1)
        lvar = l2.var(dim=1, unbiased=False)
        lrstd = (lvar + self.eps).rsqrt()

        lbuf = l2.contiguous()
        _ln_affine_kernel[(N,)](
            lbuf, lmean, lrstd,
            self.layer_norm.weight.contiguous(), self.layer_norm.bias.contiguous(),
            S2, BLOCK_SIZE=128,
        )

        return lbuf.view(N, C, H, W)
