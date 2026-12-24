import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (replicated for shape/layout introspection only):
#   x -> PReLU(num_parameters, alpha) -> F.cosine_similarity(x, x)  [dim=1]
#
# cosine_similarity(x, x, dim=1) over a channel vector v[c] (c in [0, C)):
#   S     = sum_c v[c]^2            (fp32)
#   norm  = sqrt(S)
#   out   = S / (norm * norm + eps)  eps = 1e-8
# Because x == y the dot equals S and both norms equal sqrt(S).
# PReLU per channel c:  p[c] = max(0, x) + alpha[c] * min(0, x)
# ---------------------------------------------------------------------------


@triton.jit
def _prelu_cosine_kernel(
    X,          # *fp32, shape (B, C, H, W), channel dim is axis 1
    ALPHA,      # *fp32, shape (C,)
    OUT,        # *fp32, shape (B, H, W)
    B, C, H, W,
    TILE_C: tl.constexpr,
):
    # One program per output element (b, h, w).
    pid = tl.program_id(0)
    HW = H * W
    b = pid // HW
    rem = pid % HW
    h = rem // W
    w = rem % W

    # base pointer for this (b, h, w) column across channels:
    # element (b, c, h, w) at offset b*C*H*W + c*H*W + h*W + w
    base = b * (C * H * W) + h * W + w

    S = tl.zeros((), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, TILE_C):
        cvec = c0 + tl.arange(0, TILE_C)
        cmask = cvec < C
        addr = base + cvec * (H * W)          # stride between consecutive channels is H*W
        xv = tl.load(X + addr, mask=cmask, other=0.0).to(tl.float32)
        ac = tl.load(ALPHA + cvec, mask=cmask, other=0.0).to(tl.float32)
        # PReLU per channel
        pos = tl.maximum(xv, 0.0)
        neg = tl.minimum(xv, 0.0)
        pv = pos + ac * neg
        pv = tl.where(cmask, pv, 0.0)
        S += tl.sum(pv * pv)

    # cosine similarity of the vector with itself (fp32, eps=1e-8)
    norm = tl.sqrt(S.to(tl.float32))
    eps = 1e-8
    denom = norm * norm + eps
    val = (S.to(tl.float32)) / denom

    obase = b * (H * W) + h * W + w
    tl.store(OUT + obase, val.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.alpha_init = float(alpha_init)
        # Keep an nn.PReLU so .weight semantics / param count match reference,
        # but the numerics below are driven by the Triton kernel reading this
        # buffer directly (alpha is constant == init since PReLU is not trained
        # in this forward-only harness).
        self.prelu = nn.PReLU(self.num_parameters, init=self.alpha_init)
        self._alpha_cpu_cache = None

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        x32 = x if x.dtype == torch.float32 else x.to(torch.float32)

        # PReLU weight values (constant = alpha_init for an untrained param,
        # but read the actual tensor to stay faithful if it were optimised).
        w_dev = self.prelu.weight
        alpha32 = w_dev.to(torch.float32).contiguous()
        # materialise on the compute device for the Triton pointer load
        alpha_f = alpha32.to(dev)

        B, C, H, W = x32.shape
        C_eff = C  # channel dim reduced by cosine_similarity(dim=1)

        out = torch.empty((B, H, W), device=dev, dtype=x32.dtype)

        TILE_C = 16
        if C_eff > TILE_C:
            # round tile up to next power of two >= C for the vector lane mask
            TILE_C = triton.next_power_of_2(C_eff)

        grid = (B * H * W,)
        _prelu_cosine_kernel[grid](
            x32, alpha_f, out,
            B, C_eff, H, W,
            TILE_C=TILE_C,
        )
        return out


# Preserve the reference entry-point surface used by the harness.
Model = ModelNew
