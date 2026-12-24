import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, D, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + r * D + d)
    idx = tl.arange(0, BLOCK_SIZE).to(tl.int32)
    # One-hot comparison with stable tie-break:
    # rank[j] = count of k with (x[k] < x[j]) OR (x[k] == x[j] AND k < j)
    lt = x[:, None] < x[None, :]
    eq = x[:, None] == x[None, :]
    ktj = idx[:, None] < idx[None, :]
    onehot = lt | (eq & ktj)
    rank = tl.sum(onehot.to(tl.int32), 0)
    # gather sorted index at column r: sorted_index = idx where rank == r
    sel = (rank == r).to(tl.int32)
    sorted_idx = tl.sum(idx * sel, 0)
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
