import torch
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(X, Out, CD, BLOCK_K: tl.constexpr, BLOCK_CD: tl.constexpr):
    # Elementwise mish over a (A, K, CD) tensor: y = x * sigmoid(x).
    # 2-D grid: dim 0 = A, dim 1 = CD // BLOCK_CD. The CD loop bound is a
    # compile-time constant, so there is no runtime loop induction variable.
    a = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_CD
    k = tl.arange(0, BLOCK_K)
    for c in range(c0, c0 + CD, BLOCK_CD):
        cd = c + tl.arange(0, BLOCK_CD)
        base = a * CD * BLOCK_K + cd[None, :]
        x = tl.load(X + base + k[:, None] * CD).to(tl.float32)
        y = x * tl.sigmoid(x)
        tl.store(Out + base + k[:, None] * CD, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        A, K = x.shape[0], x.shape[1]
        CD = x.numel() // (A * K)
        s = torch.cumsum(x, dim=1).reshape(A, K, CD)
        out2 = torch.empty_like(s)
        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_CD = 1024
        grid = (A, CD // BLOCK_CD)
        _mish_kernel[grid](s, out2, CD, BLOCK_K=BLOCK_K, BLOCK_CD=BLOCK_CD)
        return out2.reshape(orig_shape)
