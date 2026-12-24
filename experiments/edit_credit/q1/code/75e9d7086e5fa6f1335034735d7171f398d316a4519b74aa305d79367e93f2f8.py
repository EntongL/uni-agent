import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    eps,
    N,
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

    y = (xc * rstd) * w + b
    y = tl.where(mask, y, 0.0)
    s = tl.sum(y, 0)

    tl.store(out_ptr + row, s.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features)
        self.num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        eps = self.layer_norm.eps

        out = torch.empty((B,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_sum_kernel[(B,)](
            x, w, b, out,
            eps, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
