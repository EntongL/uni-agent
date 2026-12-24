import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = X_ptr + row * N
    wbase = W_ptr
    bbase = B_ptr
    ybase = Y_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    xs = x * x

    mean = tl.sum(xs, axis=0) / N
    diff = tl.where(mask, xs - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(wbase + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bbase + offs, mask=mask, other=0.0).to(tl.float32)

    out = (xs - mean) * rstd * w + b
    tl.store(ybase + offs, out.to(Y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = self.in_features
        x2d = x.reshape(-1, N)
        M = x2d.shape[0]
        y = torch.empty_like(x2d)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _square_layernorm_kernel[(M,)](
            x2d, self.weight, self.bias, y,
            N, self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y.reshape(shape)
