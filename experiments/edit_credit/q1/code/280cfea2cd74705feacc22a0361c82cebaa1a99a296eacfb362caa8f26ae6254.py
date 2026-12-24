import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_kernel(
    x_ptr,          # *f32 input, shape (M, N)
    w_ptr,          # *f32 weight, shape (N,)
    b_ptr,          # *f32 bias,   shape (N,)
    out_ptr,        # *f32 output, shape (M, N)
    M, N,
    eps,
    BLOCK_SIZE_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N

    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N

    x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    y = (xc * rstd) * w + b
    y = tl.where(mask, y, 0.0)

    obase = out_ptr + row * N
    tl.store(obase + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            N = int(normalized_shape[-1])
        else:
            N = int(normalized_shape)
        self.N = N
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(N))
        self.bias = nn.Parameter(torch.zeros(N))

    def forward(self, x):
        x = x.contiguous()
        M = x.numel() // self.N
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        N = self.N
        BLOCK_SIZE_N = triton.next_power_of_2(N)
        _layer_norm_fwd_kernel[(M,)](
            x, self.weight, self.bias, out,
            M, N, self.eps,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )
        return out
