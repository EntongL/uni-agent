import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_max_kernel(x, indices, out,
                             batch_size, features, idx_len,
                             BLOCK_SIZE: tl.constexpr):
    # Each program handles one index column j
    j = tl.program_id(0)
    idx_val = tl.load(indices + j)
    # reduce over batch dimension
    block_start = tl.num_programs(0) * 0  # not used; loop over batch in this prog
    acc = float('-inf')
    for i in range(0, batch_size):
        val = tl.load(x + i * features + idx_val)
        acc = tl.maximum(acc, val)
    tl.store(out + j, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, index_dim, max_dim):
        super().__init__()
        self.input_size = input_size
        self.index_dim = index_dim
        self.max_dim = max_dim

    def forward(self, x, indices):
        # x shape: (batch_size, features)
        # index_dim = 1, max_dim = 0 as in reference
        batch_size, features = x.shape
        idx_len = indices.shape[0]
        out = torch.empty((idx_len,), device=x.device, dtype=x.dtype)
        _index_select_max_kernel[(idx_len,)](x, indices, out,
                                             batch_size, features, idx_len,
                                             BLOCK_SIZE=1)
        return out
