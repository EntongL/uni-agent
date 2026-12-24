import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused GEMV + GLU + diag-extract kernel.
#
# Reference semantics (batch_size == 1):
#   y  = x @ W.T + b          # x: (1, K),  W: (Out, K),  b: (Out,)  -> y: (1, Out)
#   a  = y[:, :D]             # D = Out // 2
#   g  = y[:, D:]
#   o  = a * sigmoid(g)       # (1, D)
#   out = o[0]                # (D,)   (torch.diag of a 1-D tensor is the identity)
#
# Each program computes ONE final element out[d] for d in [0, D):
#   out[d] = (dot(x, W[d])    + b[d]) * sigmoid((dot(x, W[d+D]) + b[d+D]))
# The two dots are accumulated over k in [0, K) in K_BLOCK tiles.
# ---------------------------------------------------------------------------
@triton.jit
def _glu_gemv_diag_kernel(
    x_ptr,        # (K,)      first (only) row of the input activation
    W_ptr,        # (Out, K)  linear weight, row-major: W[o, k] at o*K + k
    b_ptr,        # (Out,)    linear bias
    out_ptr,      # (D,)      result
    K,            # input feature count (scalar)
    D,            # GLU output half-size (scalar)
    K_BLOCK: tl.constexpr,
):
    d = tl.program_id(0)          # which final element, in [0, D)

    pa = 0.0
    pg = 0.0
    for _k0 in tl.range(0, K, K_BLOCK):
        k_off = _k0 + tl.arange(0, K_BLOCK)
        k_mask = k_off < K
        xv = tl.load(x_ptr + k_off, mask=k_mask, other=0.0).to(tl.float32)
        wa = tl.load(W_ptr + d * K + k_off, mask=k_mask, other=0.0).to(tl.float32)
        wg = tl.load(W_ptr + (d + D) * K + k_off, mask=k_mask, other=0.0).to(tl.float32)
        pa += tl.sum(xv * wa)
        pg += tl.sum(xv * wg)

    ba = tl.load(b_ptr + d).to(tl.float32)
    bg = tl.load(b_ptr + (d + D)).to(tl.float32)

    ya = pa + ba
    yg = pg + bg

    sig = 1.0 / (1.0 + tl.exp(-yg))
    res = ya * sig

    tl.store(out_ptr + d, res.to(out_ptr.dtype.element_ty))


def _glu_linear_params(glu):
    """Return (W, b) for the Linear inside an nn.GLU, robust to layout.

    nn.GLU exposes its affine map either as a `.lin` submodule (older torch) or
    with weight/bias promoted to direct parameters (newer torch). In both cases
    there is exactly one 2-D parameter (Out, K) and one 1-D parameter (Out,).
    """
    named = list(glu.named_parameters())
    w2 = None
    b1 = None
    for _n, p in named:
        if p.dim() == 2:
            if w2 is None:
                w2 = p
        elif p.dim() == 1:
            if b1 is None:
                b1 = p
    if w2 is None:
        # Last-ditch: a `.lin`-style nested module that named_parameters missed
        # would already have been caught; fall back to explicit attribute.
        w2 = glu.lin.weight
        b1 = glu.lin.bias
    return w2, b1


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        # Mirror the reference construction exactly so parameter shapes/layout
        # are identical to the baseline Model.
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        W, b = _glu_linear_params(self.glu)   # W: (Out, K), b: (Out,)
        Out = W.shape[0]
        K = W.shape[1]
        D = Out // 2

        out_dtype = x.dtype
        out = torch.empty((D,), dtype=out_dtype, device=x.device)

        x_row = x.reshape(-1)
        if not x_row.is_contiguous():
            x_row = x_row.contiguous()
        Wc = W if W.is_contiguous() else W.contiguous()
        bc = b if b.is_contiguous() else b.contiguous()

        kb = triton.next_power_of_2(max(1, K))
        # Single tile covers all of K when K is a power of two (the 128 case);
        # the masked loop still generalises to larger / non-pow2 K.

        def grid(meta):
            return (D,)

        _glu_gemv_diag_kernel[grid](
            x_row, Wc, bc, out,
            K, D,
            K_BLOCK=kb,
        )
        return out
