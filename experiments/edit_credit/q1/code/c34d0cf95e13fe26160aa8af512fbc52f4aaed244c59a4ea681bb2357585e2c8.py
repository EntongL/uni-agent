import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    B,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + pid * BLOCK_SIZE + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    b = tl.load(b_ptr + offs).to(tl.float32)

    mean = tl.sum(x, 0) / BLOCK_SIZE
    xc = x - mean
    var = tl.sum(xc * xc, 0) / BLOCK_SIZE
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd * w + b

    # product of y across the row: magnitudes via log-sum-exp, sign via parity
    neg_count = tl.sum(tl.where(y < 0, 1.0, 0.0), 0)
    frac = neg_count - tl.floor(neg_count / 2.0) * 2.0
    parity = tl.where(frac > 0.5, -1.0, 1.0)
    logprod = tl.sum(tl.log(tl.abs(y)), 0)
    prod = parity * tl.exp(logprod)
    tl.store(out_ptr + pid, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        N = normalized_shape[-1]
        self.register_buffer("weight", torch.ones(N))
        self.register_buffer("bias", torch.zeros(N))
        self.eps = 1e-5
        self.N = N

    def forward(self, x):
        B = x.shape[0]
        N = self.N
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _layernorm_prod_kernel[(B,)](
            x, self.weight, self.bias, out,
            B, self.eps, BLOCK_SIZE=N,
        )
        return out
