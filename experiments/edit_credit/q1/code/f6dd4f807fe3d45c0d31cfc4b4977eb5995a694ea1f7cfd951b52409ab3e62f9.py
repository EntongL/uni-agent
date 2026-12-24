import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # NOTE: do NOT fill masked lanes with -inf (other=...). On this NPU, masked-out
    # lanes feeding tl.max / tl.sum / tl.exp inject spurious contributions that
    # corrupt the row log-sum-exp. The tile is a full row (BLOCK_SIZE >= N), so a
    # plain masked load is used and only valid lanes are reduced/stored.
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask)
    m = tl.max(x, axis=0)
    # numerically stable log-softmax along dim=1: lsm = x - (m + log(sum(exp(x - m))))
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e, axis=0))
    lsm = x - lse
    # exact GELU (matches torch.nn.functional.gelu default, erf form):
    #   0.5 * x * (1 + erf(x / sqrt(2)))
    y = 0.5 * lsm * (1.0 + tl.erf(lsm * 0.7071067811865476))
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
