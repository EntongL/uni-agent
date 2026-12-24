import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, M, N, K, BLOCK_SIZE: tl.constexpr):
    # X is 2D row-major with shape (M, N), stride (N, 1).
    # Diagonal element (i, i) is at offset i * N + i = i * (N + 1).
    base = X.to(tl.pointer_type(tl.float32))
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    kmask = tl.arange(0, BLOCK_SIZE) < K
    total = tl.zeros((), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        msk = offs < K
        # offset = offs * N + offs = offs * (N + 1)
        ptrs = base + offs * (N + 1)
        vals = tl.load(ptrs, mask=msk, other=0.0)
        total += tl.sum(vals)
        cnt += tl.sum(tl.where(msk, 1.0, 0.0))

    res = total / cnt
    tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = min(M, N)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 16
        _diag_mean_kernel[(1,)](x, out, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 5)]


def get_init_inputs():
    return [1]
