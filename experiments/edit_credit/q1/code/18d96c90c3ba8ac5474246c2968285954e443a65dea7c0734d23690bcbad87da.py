import torch
import torch.nn as nn

import triton
import triton.language as tl


# Fused LayerNorm over the innermost (feature) axis of a flattened row-major
# buffer laid out as (ROWS, D).  One program normalises one row of D elements.
# The whole reduction axis D is held in registers (D <= next_pow2(D)), so this
# is a single-pass, in-register Welford-free mean/var then rescale.
@triton.jit
def _ln_unit_kernel(
    XROW,          # *f32  -> ROWS * D contiguous base
    WGAMMA,        # *f32  -> D   affine scale (nn.LayerNorm weight)
    WBETA,         # *f32  -> D   affine shift (nn.LayerNorm bias)
    YROW,          # *out  -> ROWS * D contiguous base
    D,             # i32   feature width (== embedding_dim)
    inv_D,         # fp32 scalar 1.0 / D
    eps,           # fp32 scalar
    DPOW2: tl.constexpr,   # next_pow2(D)
    OUT_F32: tl.constexpr, # output element is fp32 (else f16/bf16)
):
    row = tl.program_id(0)
    d = tl.arange(0, DPOW2)
    m = d < D

    base_in = XROW + row * D
    xb = tl.load(base_in + d, mask=m, other=0.0).to(tl.float32)

    # mean over the D active lanes
    mu = tl.sum(tl.where(m, xb, 0.0), 0) * inv_D

    dx = tl.where(m, xb - mu, 0.0)
    # biased population variance (matches nn.LayerNorm, unbiased=False)
    var = tl.sum(dx * dx, 0) * inv_D
    rstd = 1.0 / tl.sqrt(var + eps)

    g = tl.load(WGAMMA + d, mask=m, other=0.0).to(tl.float32)
    bt = tl.load(WBETA + d, mask=m, other=0.0).to(tl.float32)

    y = dx * rstd * g + bt
    yout = tl.where(m, y, 0.0)
    if OUT_F32:
        ystore = yout
    else:
        ystore = yout.to(YROW.dtype.element_ty)

    tl.store(YROW + row * D + d, ystore, mask=m)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.eps = float(eps)
        # Mirror nn.LayerNorm(embedding_dim, eps): affine weight init to ones,
        # bias init to zeros.  Kept as real parameters so the Triton kernel
        # genuinely consumes the affine vectors rather than assuming identity.
        self.weight = nn.Parameter(torch.ones(self.embedding_dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        # Reference does torch.squeeze(x) (drop every size-1 dim) then
        # nn.LayerNorm(embedding_dim) over the trailing feature axis.
        xsq = torch.squeeze(x)
        D = self.embedding_dim

        # Normalise reduction axis = trailing D elements.  Flatten everything
        # upstream of it into ROWS so the kernel sees a dense (ROWS, D) view.
        lead_numel = int(xsq.numel() // D)  # product of leading dims (1 for 1-D)
        rows = lead_numel

        # Contiguous fp32 source rows; work in fp32 for reduction stability.
        src = xsq.reshape(rows, D)
        if src.dtype != torch.float32:
            src = src.contiguous().to(torch.float32)
        else:
            src = src.contiguous()

        w = self.weight.to(torch.float32).reshape(D).contiguous()
        b = self.bias.to(torch.float32).reshape(D).contiguous()

        out_f32_flag = (xsq.dtype == torch.float32)
        # Allocate the normalised buffer in fp32 always; cast the *result* view
        # back to the source dtype at the very end so dtypes line up exactly.
        ybuf32 = torch.empty((rows, D), dtype=torch.float32, device=x.device)

        DP2 = triton.next_power_of_2(D)
        _ln_unit_kernel[(rows,)](
            src, w, b, ybuf32,
            D, 1.0 / float(D), self.eps,
            DPOW2=DP2,
            OUT_F32=out_f32_flag,
        )

        # Materialise in the original dtype, then restore the squeezed shape.
        if out_f32_flag:
            yr = ybuf32
        else:
            yr = ybuf32.to(xsq.dtype)

        # reshape back to the squeezed tensor's own (possibly rank-1) shape
        if xsq.dim() == 1:
            return yr.reshape(D)
        return yr.reshape(xsq.shape)
