import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, C,
                            stride_xm, stride_ym,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    # One program per row.  C holds the per-row scalar -log(sum(exp(x - max))).
    #   log-softmax row = x + C
    #   GELU (exact erf form) x*Phi(0.7071067811865476*x) == x*sigmoid(0.7071067811865476*x)
    # so the elementwise op is x * sigmoid(0.7071067811865476 * (x + C)).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base_x = X + row * stride_xm
    base_y = Y + row * stride_ym
    x = tl.load(base_x + offs, mask=mask, other=float('-inf'))
    c = tl.load(C + row)
    sh = 0.7071067811865476
    y = (x + c) * tl.sigmoid(sh * (x + c))
    tl.store(base_y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        xm = x.max(dim=1, keepdim=True).values          # row max
        logsumexp = (xm + (x - xm).exp().sum(dim=1, keepdim=True).log()).reshape(M)
        c = (-logsumexp).contiguous()                   # per-row -log(sum(exp(x - max)))
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](
            x, y, c,
            x.stride(0), y.stride(0),
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
