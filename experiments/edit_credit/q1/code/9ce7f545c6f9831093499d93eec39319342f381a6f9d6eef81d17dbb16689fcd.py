import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    if m == float("-inf"):
        lse = float("-inf")
    else:
        s = tl.sum(tl.exp(x - m), axis=0)
        lse = m + tl.log(s)
    isinf = tl.abs(lse) == float("inf")
    tl.store(Y + row, isinf)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, features = x.shape
        y = torch.empty((batch,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = triton.next_power_of_2(features)
        _logsumexp_isinf_kernel[(batch,)](x, y, features, BLOCK_SIZE=BLOCK_SIZE)
        return y
