import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused PReLU -> Softplus elementwise kernel.
#
#   t   = PReLU(x)          = where(x > 0, x, w * x)      (w = learned weight)
#   out = Softplus(t)       = where(t > threshold, t,
#                                   log1p(exp(beta * t)) / beta)
#
# Matches torch.nn.PReLU / torch.nn.Softplus defaults (beta=1.0, thr=20.0).
# ---------------------------------------------------------------------------
@triton.jit
def _fused_prelu_softplus_kernel(
    X,                       # *f32  input  (flattened view, contiguous)
    W,                       # *f32  PReLU weight scalar (param pointer)
    OUT,                     # *f32  output
    n_elems,                 # i32   total element count
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elems

    w = tl.load(W)  # scalar weight

    x = tl.load(X + offs, mask=mask)
    # PReLU: elementwise where
    prelu = tl.where(x > 0.0, x, w * x)

    # Softplus with threshold gating to mirror torch F.softplus(beta=1, thr=20)
    beta = 1.0
    threshold = 20.0
    bt = beta * prelu
    exp_t = tl.exp(bt)
    sp_body = tl.log(1.0 + exp_t) / beta
    sp = tl.where(bt > threshold, prelu, sp_body)

    tl.store(OUT + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # Instantiate the SAME modules so the PReLU weight default (0.25 in
        # this build) and Softplus beta/threshold exactly mirror reference.Model.
        self.prelu = nn.PReLU()
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        xflat = x_in.view(-1)
        n = xflat.numel()
        out = torch.empty_like(xflat)

        BLOCK_SIZE = 1024
        # grid over flattened elements (kept well under 65535 programs)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fused_prelu_softplus_kernel[grid](
            xflat, self.prelu.weight, out, n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x_in.shape)
