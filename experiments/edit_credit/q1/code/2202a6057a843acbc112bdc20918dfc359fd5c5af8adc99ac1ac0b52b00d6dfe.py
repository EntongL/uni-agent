import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_any_row_kernel(
    x_ptr,      # *fp, contiguous (R, N) view; last dim N
    w_ptr,      # *fp weight (N,)
    b_ptr,      # *fp bias (N,)
    flag_ptr,   # *i32 single-element global OR accumulator (pre-zeroed)
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0)

    x_mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - x_mean, 0.0)
    xvar = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(xvar + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    y = (x - x_mean) * rstd * w + b
    y = tl.where(mask, y, 0.0)

    # torch.any on a float tensor == any element != 0.0
    nz = (y != 0.0) & mask
    local_any = tl.max(tl.where(nz, 1, 0), 0)
    tl.atomic_max(flag_ptr, local_any.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
        self._eps = float(eps)
        if isinstance(normalized_shape, (tuple, list)):
            _n = 1
            for _s in normalized_shape:
                _n *= int(_s)
            self._N = _n
        else:
            self._N = int(normalized_shape)

    def forward(self, x):
        ln = self.layer_norm
        w = ln.weight
        b = ln.bias
        eps = self._eps
        N = self._N

        dev = x.device
        x2 = x.reshape(-1, N)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        R = x2.shape[0]

        # single-element int32 accumulator, zeroed on-device (triton-visible storage)
        flag = torch.zeros((1,), device=dev, dtype=torch.int32)

        BLOCK_N = triton.next_power_of_2(N)
        _ln_any_row_kernel[(R,)](
            x2, w, b, flag,
            N, eps,
            BLOCK_N=BLOCK_N,
        )

        # returned tensor storage originates from the triton atomic destination
        out = flag.to(torch.bool).reshape(())
        return out
