import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, N, OUT_N,
                              CHUNK: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # X: 1-D contiguous of length N.  OUT_N = 32.
    # Partition N into OUT_N groups of size CHUNK = N/OUT_N.
    # s[g] = sum over group g;  p = softmax over OUT_N;  out (rank-1, 512).
    pid = tl.program_id(0)
    j = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask = j < OUT_N
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for c in range(0, CHUNK):
        idx = j * CHUNK + c
        acc += tl.load(X + idx, mask=mask, other=0.0)
    x = tl.where(mask, acc, float('-inf'))
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e)
    y = e / s
    tl.store(Out + j, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out_n = 32
        out = torch.empty((n,), device=x.device, dtype=torch.float32)
        chunk = max(1, n // out_n)
        grid = (triton.cdiv(out_n, 32),)
        _sum_softmax_tril_kernel[grid](
            x, out, n, out_n,
            CHUNK=chunk, BLOCK_OUT=32,
        )
        return out
