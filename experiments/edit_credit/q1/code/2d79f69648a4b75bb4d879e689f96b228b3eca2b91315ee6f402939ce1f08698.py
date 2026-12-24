import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    N, eps,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(base + offs, mask=mask)

    # mean / var over features (denominator N)
    mean = tl.sum(xv) / N
    xc = tl.where(mask, xv - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    wv = tl.load(w_ptr + offs, mask=mask)
    bv = tl.load(b_ptr + offs, mask=mask)
    y = xc * rstd * wv + bv
    s = tl.sum(y)
    tl.store(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features)
        self._N = num_features
        self._eps = self.layer_norm.eps
        self._dev = self.layer_norm.weight.device

    def forward(self, x):
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        if not torch.is_tensor(w):
            w = torch.ones_like(b)
        x = x.contiguous()
        out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
        N = self._N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_sum_kernel[(x.shape[0],)](
            x, w, b, out,
            N, self._eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
