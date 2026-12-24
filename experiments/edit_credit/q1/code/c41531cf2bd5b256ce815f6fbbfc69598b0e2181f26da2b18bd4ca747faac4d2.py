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
    N,
    eps,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + pid * N + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    b = tl.load(b_ptr + offs).to(tl.float32)

    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd * w + b

    prod = tl.prod(y, 0)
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
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _layernorm_prod_kernel[(B,)](
            x, self.weight, self.bias, out,
            B, self.N, self.eps,
        )
        return out
