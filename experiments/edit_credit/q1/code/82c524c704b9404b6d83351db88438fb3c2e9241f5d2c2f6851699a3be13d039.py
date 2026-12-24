import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row (dim 0 index = pid), reduce over dim 1
    # input shape: [M, N, 5, 5]; row size = N*25
    row = X + pid * N * 25
    m = tl.full([1], float('inf'), dtype=tl.float32)
    for i in range(0, N, BLOCK_N):
        offs = i + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(row + offs * 25, mask=mask, other=float('inf'))
        # each element is a 5x5 block; load it
        r = tl.arange(0, 8)
        c = tl.arange(0, 8)
        block = tl.load(row + offs * 25 + r * 5 + c,
                        mask=mask[:, None] & (r < 5)[None, :] & (c < 5)[:, None],
                        other=float('inf'))
        m = tl.minimum(m, tl.min(block, axis=0))
    result = tl.min(m, axis=0)
    tl.store(Out + pid, result * result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        m = x.shape[0]
        n = x.shape[1]
        out = torch.empty((m,), device=x.device, dtype=torch.float32)
        _min_mul_kernel[(m,)](x, out, n, BLOCK_N=32)
        return out
