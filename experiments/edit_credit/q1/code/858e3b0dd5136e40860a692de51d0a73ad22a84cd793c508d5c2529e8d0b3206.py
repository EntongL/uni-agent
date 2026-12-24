import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_sum_kernel(
    X, W, B, Out,
    stride_xb, stride_ob,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xptr = X + row * stride_xb + offs
    x = tl.load(xptr, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = (x - mean) * rstd
    yn = xn * w + b
    s = tl.sum(tl.where(mask, yn, 0.0), 0)

    optr = Out + row * stride_ob
    tl.store(optr, s.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, x):
        x = x.contiguous()
        x2d = x.reshape(-1, x.shape[-1])
        B, N = x2d.shape
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        eps = float(self.layer_norm.eps)

        out_dtype = x2d.dtype
        y = torch.empty((B,), device=x2d.device, dtype=out_dtype)

        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N > 16384:
            BLOCK_N = 16384
        _ln_row_sum_kernel[(B,)](
            x2d, w, b, y,
            x2d.stride(0), 1,
            N=N, BLOCK_N=BLOCK_N, eps=eps,
        )

        if x.dim() == 2:
            return y
        return y.reshape(tuple(x.shape[:-1]))


def get_inputs():
    batch_size, num_features = 64, 128
    x = torch.randn(batch_size, num_features)
    return [x]


def get_init_inputs():
    num_features = 128
    num_classes = 10
    return [num_features, num_classes]
