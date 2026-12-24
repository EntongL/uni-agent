import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_kernel(
    x_ptr,          # *fp, shape (R, N) row-major contiguous view over last dim N
    w_ptr,          # *fp weight (N,)
    b_ptr,          # *fp bias (N,)
    out_ptr,        # *fp output (R, N)
    eps,
    N,              # normalized shape (compile-time multiple handling via BLOCK)
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)

    # mean / var over the normalized axis
    x_mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - x_mean, 0.0)
    xvar = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(xvar + eps)

    w = tl.load(w_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    y = (x - x_mean) * rstd * w + b
    y = tl.where(mask, y, 0.0)

    obase = out_ptr + row * N
    tl.store(obase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
        self._eps = eps
        self._N = int(torch.tensor(normalized_shape).prod()) if isinstance(
            normalized_shape, (tuple, list)) else int(normalized_shape)

    def forward(self, x):
        ln = self.layer_norm
        w = ln.weight
        b = ln.bias
        eps = self._eps
        N = self._N

        # x: (..., N). Flatten leading dims into rows; last dim N contiguous.
        orig_shape = x.shape
        x2 = x.reshape(-1, N)
        R = x2.shape[0]

        # ensure contiguous for pointer arithmetic on last dim
        if not x2.is_contiguous():
            x2 = x2.contiguous()

        y2 = torch.empty_like(x2)

        BLOCK_N = triton.next_power_of_2(N)
        _ln_row_kernel[(R,)](
            x2, w, b, y2,
            eps, N,
            BLOCK_N=BLOCK_N,
        )

        res = torch.any(y2)
        return res
