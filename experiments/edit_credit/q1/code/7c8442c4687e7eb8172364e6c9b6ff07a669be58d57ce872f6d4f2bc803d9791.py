import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_prod_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    ay = tl.abs(y)
    # product magnitude in log2 domain (log2(|1|)=0, exact), then sign from parity
    logsum = tl.sum(tl.log2(ay), 0)
    negcnt = tl.sum(tl.where((y < 0) & mask, 1.0, 0.0), 0)
    sgn = tl.where(tl.floor(negcnt) % 2 < 0.5, 1.0, -1.0)
    prod = sgn * tl.exp2(logsum)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            self.normalized_shape = tuple(normalized_shape)
        else:
            self.normalized_shape = (normalized_shape,)
        n = self.normalized_shape[-1]
        self.register_buffer("weight", torch.ones(n, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(n, dtype=torch.float32))
        self.eps = 1e-5
        self.N = n

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        out = torch.empty(B, 1, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(self.N)
        _layer_norm_prod_kernel[(B,)](
            x,
            self.weight,
            self.bias,
            out,
            self.N,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
