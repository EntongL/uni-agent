import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + cols)  # (N,)

    # ranks[i] = count of j where (x[j] < x[i]) or (x[j] == x[i] and j < i)
    # Tile over j to avoid N x N
    ranks = tl.zeros((N,), dtype=tl.int32)
    for off in range(0, N, BLOCK):
        block_cols = off + tl.arange(0, BLOCK)  # (BLOCK,)
        x_block = tl.load(x_ptr + row * N + block_cols)  # (BLOCK,)
        # less[j, i] = x_block[j] < x[i], shape (BLOCK, N)
        less = (x_block[:, None] < x[None, :]).to(tl.int32)
        # equal_less[j, i] = (x_block[j] == x[i]) and (block_cols[j] < cols[i])
        equal_less = ((x_block[:, None] == x[None, :]) & (block_cols[:, None] < cols[None, :])).to(tl.int32)
        # sum over j (axis=0) to get contribution to each i
        ranks += tl.sum(less, axis=0) + tl.sum(equal_less, axis=0)  # (N,)

    # out[p] = sin(i) where ranks[i] == p
    for off in range(0, N, BLOCK):
        block_p = off + tl.arange(0, BLOCK)  # (BLOCK,)
        # match[i, p] = (ranks[i] == block_p[p]), shape (N, BLOCK)
        match = (ranks[:, None] == block_p[None, :]).to(tl.float32)
        result_idx = tl.sum(cols.to(tl.float32)[:, None] * match, axis=0)  # (BLOCK,)
        tl.store(out_ptr + row * N + block_p, tl.sin(result_idx))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_size]
        _argsort_sin_kernel[(x.shape[0],)](x, out, N=N, BLOCK=32)
        return out
