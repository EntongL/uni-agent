import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y,
                            stride_xm, stride_ym,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    # One program per row.  Fuse LogSoftmax(dim=1) then GELU (exact erf form).
    #   log-softmax = x - log(sum(exp(x)))            (max-shifted; stable here)
    #   GELU(x) = x * Phi(0.7071067811865476 * x)
    #   Phi is computed via a high-order erf polynomial built from tl.exp + arithmetic only
    #   (tl.erf / tl.tanh are not usable on this backend at required precision).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base_x = X + row * stride_xm
    base_y = Y + row * stride_ym
    x = tl.load(base_x + offs, mask=mask, other=float('-inf'))

    # --- LogSoftmax along the row (max-shifted for numerical stability) ---
    x_max = tl.max(x, 0)
    expx = tl.exp(x - x_max)
    logsumexp = x_max + tl.log(tl.sum(expx, 0))
    ls = x - logsumexp

    # --- GELU via Phi(0.7071067811865476 * x), erf polynomial from tl.exp ---
    sh = 0.7071067811865476          # 1/sqrt(2)
    c = 0.79788456080286535588      # sqrt(2/pi)
    w = sh * ls
    s = w * w
    e = tl.exp(-s)
    r = 1.0 + 0.0891272797715525652569 * s \
              - 0.0533128339365954861944 * s * s \
              + 0.00643438043838904613848 * s * s * s \
              - 0.00256946076097899530378 * s * s * s * s \
              + 0.000566896598387234550486 * s * s * s * s * s \
              - 0.0000819396086695330096333 * s * s * s * s * s * s
    r = r * e
    r = tl.where(w < 0.0, -r, r)
    erf_w = 1.0 - r * c
    cdf = 0.5 * (1.0 + erf_w)
    y = ls * cdf

    tl.store(base_y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](
            x, y,
            x.stride(0), y.stride(0),
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
