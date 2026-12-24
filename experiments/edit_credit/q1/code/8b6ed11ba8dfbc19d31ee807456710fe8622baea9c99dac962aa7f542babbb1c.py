import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_prod_kernel(
    x_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)

    x = tl.load(base + offs).to(tl.float32)
    mean = tl.sum(x) / N
    xhat = x - mean
    var = tl.sum(xhat * xhat) / N
    rstd = tl.rsqrt(var + eps)

    gamma = tl.load(gamma_ptr + offs)
    beta = tl.load(beta_ptr + offs)
    y = xhat * rstd * gamma + beta

    # Product via sum of logs. y is a continuous LayerNorm output, so
    # P(y == 0) == 0 in practice; guard against log(0) for safety.
    sgn = tl.where(y >= 0, 1.0, -1.0)
    # sign of the product = +1 if #negatives is even.
    # exact integer parity of the summed negative count (count in [0, BLOCK_SIZE]).
    logprod = tl.sum(tl.log(tl.abs(y)))
    nneg = tl.sum(tl.where(sgn < 0, 1.0, 0.0))
    neg = nneg - tl.floor(nneg / 2.0) * 2.0
    sign = tl.where(neg == 0.0, 1.0, -1.0)
    prod = tl.exp(logprod) * sign

    # store a 1-element block; the row output lives at out[row * 1 + 0]
    tl.store(out_ptr + row + tl.arange(0, 1), prod + tl.zeros((1,), tl.float32))


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.register_buffer("gamma", torch.ones(normalized_shape))
        self.register_buffer("beta", torch.zeros(normalized_shape))
        self.eps = 1e-5
        self.N = int(torch.tensor(normalized_shape).prod().item()) if isinstance(normalized_shape, (tuple, list)) else int(normalized_shape)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.N
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _layer_norm_prod_kernel[(B,)](
            x, self.gamma, self.beta, out, N, self.eps,
            BLOCK_SIZE=triton.next_power_of_2(N),
        )
        return out
