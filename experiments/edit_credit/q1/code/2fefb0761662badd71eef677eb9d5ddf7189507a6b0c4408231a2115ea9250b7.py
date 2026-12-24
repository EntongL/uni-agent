import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, D, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + r * D + d)
    idx = tl.arange(0, BLOCK_SIZE).to(tl.int32)

    # One-hot comparison via tl.dot (int8) to keep UB small (no int32 matrix).
    # lt[j,k] = x[k] < x[j]
    lt = tl.dot(x.to(tl.int8)[:, None], (1 - x.to(tl.int8))[None, :]) > 0
    # eq[j,k] = x[k] == x[j]
    eq = tl.dot(x.to(tl.int8)[:, None], x.to(tl.int8)[None, :]) > 0
    # ktj[k,j] = k < j  (stable tie-break: smaller index wins)
    ktj = (idx[:, None] < idx[None, :]).to(tl.int8)

    # m[j,k] = (x[k] < x[j]) | (x[k] == x[j] & k < j)   -> rank[j] = sum_k m[j,k]
    m = lt.to(tl.int8) | (eq.to(tl.int8) & ktj)
    rank = tl.dot(m, tl.full((BLOCK_SIZE, 1), 1, tl.int8), out_dtype=tl.int32).reshape([BLOCK_SIZE])

    # stable gather of the index k whose rank equals column r
    onehot = (rank[None, :] == r).to(tl.int8)
    sorted_idx = tl.max(idx[None, :] * onehot, 0)

    v = tl.sin(sorted_idx.to(tl.float32))
    tl.store(OUT + r * D + d, v)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        D = x.shape[self.input_size]
        out = torch.empty_like(x)
        rows = x.numel() // D
        BLOCK_SIZE = triton.next_power_of_2(D)
        _argsort_sin_kernel[(rows,)](x, out, D, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(shape)
