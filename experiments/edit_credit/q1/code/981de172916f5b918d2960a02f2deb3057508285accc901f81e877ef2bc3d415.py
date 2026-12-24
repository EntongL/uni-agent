import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layer_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                               N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    s = tl.sigmoid(x)
    s = tl.where(mask, s, 0.0)

    mean = tl.sum(s, 0) / N
    xc = s - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    y = xc * rstd * w + b
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        batch = x.numel() // N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _sigmoid_layer_norm_kernel[(batch,)](
            x, self.weight, self.bias, out, N, self.eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
