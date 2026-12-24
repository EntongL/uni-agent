import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused ZeroPad2d + LayerNorm kernel.
#
# Reference semantics (see reference.py):
#   out = LayerNorm( transpose( ZeroPad2d(x) ) ).transpose(...)
# where LayerNorm normalises over the padded channel axis (size C + pad_l + pad_r).
# Because the padding is constant zero, every output row has the same mean/var,
# and each output value is an affine function of its interior value (weight/bias
# folded in).  A single fused Triton kernel computes the shared LN statistics
# from the interior region and writes interior values + zero padding directly.
#
# All spatial/channel dims are compile-time constants (tl.constexpr) so that
# tl.arange and the zero-fill loop bounds are constant expressions.  Shapes are
# fixed per model instance, so recompilation across shapes is not a concern.
# ---------------------------------------------------------------------------


@triton.jit
def _fused_pad_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    # interior dims
    H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    # output (padded) dims
    H2: tl.constexpr, W2: tl.constexpr, C2: tl.constexpr,
    # ln eps (float)
    eps,
):
    pid = tl.program_id(0)
    batch = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    # ---- gather the interior row x[b, :, h, w] (C values) -----------------
    c = tl.arange(0, C)
    base_x = x_ptr + batch * (H * W) + h * W + w
    xrow = tl.load(base_x + c * (H * W)).to(tl.float32)

    # ---- shared LN statistics over the interior region ---------------------
    mean = tl.sum(xrow) / C
    d = xrow - mean
    var = tl.sum(d * d) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- write the interior row (affine LN applied) ------------------------
    base_out = out_ptr + batch * (H2 * W2) + h * W2 + w
    yrow = w_ptr * xrow + b_ptr
    tl.store(base_out + c * (H2 * W2), yrow * rstd)

    # ---- write the zero padding (same mean/var, interior==0) ---------------
    # Loop a fixed 32-lane vector over the (compile-time) pad magnitude.
    lane = tl.arange(0, 32)
    z = tl.zeros([32], tl.float32)
    for k in range(0, C2):
        m_l = (k + lane) < C2
        tl.store(base_out - (k + lane) * (H2 * W2), z, mask=m_l)
        m_r = (C + k + lane) < C2
        tl.store(base_out + (C + k + lane) * (H2 * W2), z, mask=m_r)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)

    def forward(self, x):
        B, C, H, W = x.shape
        pl, pr, pt, pb = self.padding.padding
        H2 = H + pt + pb
        W2 = W + pl + pr
        C2 = C + pl + pr

        x = x.contiguous()
        ln = self.layer_norm
        out = torch.empty((B, C2, H2, W2), device=x.device, dtype=x.dtype)

        _fused_pad_ln_kernel[(B * H * W,)](
            x, ln.weight, ln.bias, out,
            H, W, C,
            H2, W2, C2,
            ln.eps,
        )
        return out
