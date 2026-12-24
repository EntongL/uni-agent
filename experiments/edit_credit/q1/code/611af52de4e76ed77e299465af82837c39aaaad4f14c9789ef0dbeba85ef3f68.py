import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(X, W, B, OUT,
                           M, N, eps,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    xptr = X + row * N + cols
    x = tl.load(xptr, mask=mask, other=0.0)
    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    xn = xc * rstd
    y = xn * w + b
    y = tl.where(mask, y, 0.0)
    sign = tl.sum(tl.where(y < 0, -1.0, 1.0), axis=0)
    logp = tl.sum(tl.log(tl.abs(y) + 1e-30), axis=0)
    prod = tl.exp(logp) * sign

    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (list, tuple)):
            n = int(normalized_shape[-1])
        else:
            n = int(normalized_shape)
        self.n = n
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(n, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(n, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.n
        x2 = x.view(M, N)
        out = torch.empty((M, 1), dtype=x2.dtype, device=x2.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_prod_kernel[(M,)](
            x2, self.weight, self.bias, out,
            M, N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


batch_size = 64
seq_len = 128
normalized_shape = (seq_len,)


def get_inputs():
    return [torch.randn(batch_size, seq_len)]


def get_init_inputs():
    return [normalized_shape]
