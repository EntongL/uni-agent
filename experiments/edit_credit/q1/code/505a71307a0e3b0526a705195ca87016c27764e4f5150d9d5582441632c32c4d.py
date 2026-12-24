import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, M,
                         BLOCK_C: tl.constexpr):
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    nprog = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for m in range(pid0, M, nprog):
        offs = m * C + cols
        x = tl.load(X + offs, mask=mask)
        x = tl.math.tanh(x)
        mx = tl.max(x, axis=0)
        ex = tl.exp(x - mx)
        denom = tl.sum(ex, axis=0)
        y = ex / denom
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        C = orig_shape[1]
        x2 = x.reshape(-1, C)
        M = x2.shape[0]
        out = torch.empty_like(x2)
        _tanh_softmax_kernel[(256,)](x2, out, C, M, BLOCK_C=3)
        return out.reshape(orig_shape)
