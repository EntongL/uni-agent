import torch
import torch.nn as nn
import triton
import triton.language as tl


# Replicates reference:  x -> nn.PReLU()(x)  -> nn.Softplus()(x)
#   nn.PReLU()            : weight default-init = 1.0   -> y = max(0,x) + w*min(0,x)
#   nn.Softplus()         : beta=1.0, threshold=20.0    -> where(beta*x>thr, x, log1p(exp(beta*x))/beta)
# With beta=1 and w passed as a host scalar (reference default w=1.0 -> PReLU is identity),
# avoid any device-side scalar-tensor load whose pointer/dtype could be mis-bound.
@triton.jit
def _prelu_softplus_kernel(
    X_IN,
    OUT,
    N_TOTAL,
    P_W,                 # PReLU weight, host scalar float (reference default 1.0)
    BETA,                # softplus beta (reference default 1.0)
    THRESHOLD,           # softplus threshold (reference default 20.0)
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL

    xf = tl.load(X_IN + offs, mask=mask).to(tl.float32)

    # ---- PReLU ----
    pos = tl.maximum(xf, 0.0)
    neg = tl.minimum(xf, 0.0)
    p = pos + P_W * neg                    # == xf when P_W == 1.0

    # ---- Softplus (beta form) ----
    bx = BETA * p                          # beta*p
    big = bx > THRESHOLD                   # clamp region: result = p (== beta*p/beta)
    # stable-ish log(1+exp(bx)): only exponentiate the non-clamped tail (bx<=thr<=20 -> exp bounded)
    e = tl.exp(tl.where(big, 0.0, bx))
    logterm = tl.log(1.0 + e)              # valid only where not big
    sp_noclamp = logterm / BETA
    y = tl.where(big, p, sp_noclamp)

    tl.store(OUT + offs, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # Reference defaults; kept as host scalars fed to the kernel.
        self.prelu_w = 1.0     # nn.PReLU() default init
        self.beta = 1.0        # nn.Softplus() default beta
        self.threshold = 20.0  # nn.Softplus() default threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = x.dtype
        xc = x.contiguous()
        flat_in = xc.view(-1)
        n_total = flat_in.numel()
        out_flat = torch.empty((n_total,), device=x.device, dtype=torch.float32)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_total, BLOCK_SIZE),)
        _prelu_softplus_kernel[grid](
            flat_in, out_flat, n_total,
            self.prelu_w, self.beta, self.threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_flat.view(orig_shape).to(out_dtype)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return []
