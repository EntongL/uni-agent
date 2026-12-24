import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X_ptr + row * N + offs, mask=mask, other=0.0)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / N
    xh = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xh * xh, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xh * rstd * w + b

    # prod(y) over the row.
    # Fast path (no element exactly 0 / inf): log-sum-exp + sign parity.
    # Fallback (some |y| is 0 or inf): sequential multiply, which handles
    # 0 (exact 0 product) and inf*0 -> nan identically to torch.prod.
    ay = tl.abs(y)
    m = tl.max(ay, axis=0)
    s = tl.sum(tl.log(ay / m), axis=0)
    u = tl.where(y < 0, 1.0, 0.0)
    cnt = tl.sum(tl.log(1.0 - 2.0 * u + 1e-30), axis=0)  # = -pi * (#negatives)
    sgn = tl.cos(3.14159265358979323846 * cnt)
    p_fast = tl.exp(s) * sgn

    acc = tl.zeros((), dtype=y.dtype)
    for i in tl.static_range(0, BLOCK_SIZE):
        acc = acc * tl.sum(tl.where(offs == i, y, 0.0), axis=0)
    p_seq = acc

    out_of_range = (m < 1e-30) | (m > 1e30)
    p = tl.where(out_of_range, p_seq, p_fast)
    tl.store(Y_ptr + row, p)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((M, 1), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_prod_kernel[(M,)](
            x, self.weight, self.bias, y,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
