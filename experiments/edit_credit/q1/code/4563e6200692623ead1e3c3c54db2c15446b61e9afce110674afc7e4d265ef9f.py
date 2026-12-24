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
    prod = tl.exp(tl.sum(tl.log(y), 0))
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
