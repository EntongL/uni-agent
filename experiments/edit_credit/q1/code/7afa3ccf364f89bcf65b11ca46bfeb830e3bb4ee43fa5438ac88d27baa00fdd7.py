import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr, scale_ptr,
                     eps,
                     N, M,
                     HAS_W, HAS_B,
                     BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    raw = tl.load(base + offs, mask=mask)
    scale = tl.load(scale_ptr)
    x = tl.minimum(raw, scale)
    x = tl.where(mask, x, 0.0)
    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = tl.math.rsqrt(var + eps)
    xhat = xc * rstd
    if HAS_W:
        w = tl.load(w_ptr + offs, mask=mask)
    else:
        w = tl.full((BLOCK_N,), 1.0, tl.float32)
    if HAS_B:
        b = tl.load(b_ptr + offs, mask=mask)
    else:
        b = tl.full((BLOCK_N,), 0.0, tl.float32)
    y = xhat * w + b
    tl.store(out_ptr + row * N + offs, y, mask=mask)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features, eps, elementwise_affine)
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self._num_features = num_features
        self._eps = float(eps)
        self._elementwise_affine = bool(elementwise_affine)

    def forward(self, x):
        dev = x.device
        x = x.contiguous()
        orig_dtype = x.dtype
        xf = x.float()
        x2d = xf.view(-1, self._num_features)
        M = x2d.shape[0]
        N = self._num_features
        out = torch.empty_like(x2d)
        if self._elementwise_affine:
            w = self.layer_norm.weight
            b = self.layer_norm.bias
            HAS_W = 1
            HAS_B = 1
        else:
            w = xf
            b = xf
            HAS_W = 0
            HAS_B = 0
        BLOCK_N = triton.next_power_of_2(max(1, N))
        _ln_fused_kernel[(M,)](
            x2d, w, b, out, self.scale,
            self._eps, N, M, HAS_W, HAS_B,
            BLOCK_N=BLOCK_N,
        )
        return out.view_as(xf).to(orig_dtype)
