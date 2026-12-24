import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out, N, L, OUT_L, BLOCK_SIZE: tl.constexpr):
    """out[row, j] = avg_pool1d(mish(x[row]), kernel=2, stride=2)[j]
    = 0.5 * (mish(x[row, 2j]) + mish(x[row, 2j+1]))
    """
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    offs = col0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < OUT_L
    base = X + row * L
    x0 = tl.load(base + 2 * offs, mask=mask)
    x1 = tl.load(base + 2 * offs + 1, mask=mask)
    m0 = x0 * tl.sigmoid(x0)
    m1 = x1 * tl.sigmoid(x1)
    out = 0.5 * (m0 + m1)
    tl.store(Out + row * OUT_L + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        in_shape = x.shape
        L = in_shape[-1]
        OUT_L = L // 2
        N = x.numel() // L
        x2d = x.reshape(N, L)
        out2d = torch.empty((N, OUT_L), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        _mish_avgpool1d_kernel[(N, triton.cdiv(OUT_L, BLOCK_SIZE))](
            x2d, out2d, N, L, OUT_L, BLOCK_SIZE=BLOCK_SIZE)
        return out2d.reshape(in_shape[:-1] + (OUT_L,))
