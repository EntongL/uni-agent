import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_any(X, W, B, FLAG,
                N, eps,
                HAS_AFFINE: tl.constexpr,
                BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    xz = tl.where(mask, x, 0.0)
    mean = tl.sum(xz, 0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    norm = diff * rstd
    if HAS_AFFINE:
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
        y = norm * w + b
    else:
        y = norm
    nz = (y != 0.0) & mask
    row_any = tl.max(tl.where(nz, 1, 0), 0)
    tl.atomic_or(FLAG, row_any)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
        self._eps = eps
        self._affine = elementwise_affine

    def forward(self, x):
        N = x.shape[-1]
        x2d = x.reshape(-1, N)
        M = x2d.shape[0]
        dev = x.device
        flag = torch.zeros(1, dtype=torch.int32, device=dev)
        BLOCK_N = triton.next_power_of_2(N)
        if self._affine:
            w = self.layer_norm.weight
            b = self.layer_norm.bias
        else:
            w = x2d  # dummy pointer, not dereferenced
            b = x2d
        _ln_row_any[(M,)](x2d, w, b, flag, N, self._eps,
                          HAS_AFFINE=self._affine, BLOCK_N=BLOCK_N)
        res = (flag > 0).to(torch.bool)
        return res.reshape(())
