import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(
    X_IN,
    W_P,                       # scalar PReLU weight (default 1.0)
    OUT,
    N_TOTAL,
    THRESHOLD,                 # softplus threshold (beta*x compared here)
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL

    x = tl.load(X_IN + offs, mask=mask)

    # PReLU with learnable weight w: y = max(0,x) + w * min(0,x)
    w_val = tl.load(W_P)
    pos = tl.maximum(x, 0.0)
    neg = tl.minimum(x, 0.0)
    prelu = pos + w_val * neg

    # Softplus with beta=1, threshold: log1p(exp(p)) but clamp when p > threshold
    # Reference nn.Softplus(beta=1, threshold=20):
    #   cond = (beta*x) > threshold ; result = x*beta/beta where cond else log(1+exp(beta*x))/beta
    # With beta=1: where(p > threshold, p, log(1+exp(p)))
    big = prelu > THRESHOLD
    # exp guarded to avoid overflow in the else branch: only compute exp where not big
    exp_arg = tl.where(big, prelu, prelu)  # keep full precision path
    # numerically stable softplus: use log1p(exp(p)); for large p the where selects p anyway
    e = tl.exp(tl.where(big, 0.0, prelu))   # exp(0)=1 when big -> log1p(1)=log2 irrelevant
    sp_noclamp = tl.math.log1p(e)
    soft = tl.where(big, prelu, sp_noclamp)

    tl.store(OUT + offs, soft, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # PReLU weight default-init = 1.0 (single parameter)
        self.prelu_w = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
        self.beta = 1.0
        self.threshold = 20.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        dev = x.device
        out_dtype = x.dtype
        xc = x.contiguous().view(-1)
        n_total = xc.numel()
        out = torch.empty_like(xc)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_total, BLOCK_SIZE),)
        _prelu_softplus_kernel[grid](
            xc, self.prelu_w, out,
            n_total,
            self.threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(orig_shape).to(out_dtype)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return []
