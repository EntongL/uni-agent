import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_layernorm_kernel(
    X, M, Y,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * BLOCK_SIZE + offs)

    # IEEE-754 float32: a value is infinite iff |x| > max finite float32.
    # |inf| = inf > max_f32 -> True; |nan| comparisons are False; finite -> False.
    isinf = tl.abs(x) > 3.4028234663852886e38

    mean = tl.sum(x, axis=0) / BLOCK_SIZE
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / BLOCK_SIZE
    rstd = tl.rsqrt(var + eps)
    y = xc * rstd

    tl.store(M + row * BLOCK_SIZE + offs, isinf)
    tl.store(Y + row * BLOCK_SIZE + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, D = x.shape
        y = torch.empty_like(x)
        m = torch.empty(N, D, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _isinf_layernorm_kernel[(N,)](x, m, y, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return m, y
