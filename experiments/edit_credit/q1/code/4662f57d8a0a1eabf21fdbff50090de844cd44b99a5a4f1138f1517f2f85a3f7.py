import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_max_kernel(x_ptr, indices_ptr, out_ptr,
                             batch_size, num_indices,
                             BLOCK_B: tl.constexpr):
    # each program handles one index position j
    j = tl.program_id(0)
    idx = tl.load(indices_ptr + j)
    # loop over batch dimension in blocks
    max_val = float('-inf')
    for b_start in range(0, batch_size, BLOCK_B):
        b_offsets = b_start + tl.arange(0, BLOCK_B)
        mask = b_offsets < batch_size
        vals = tl.load(x_ptr + b_offsets * x_ptr.stride(0) + idx, mask=mask)
        max_val = tl.maximum(max_val, tl.max(vals))
    tl.store(out_ptr + j, max_val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, index_dim, max_dim):
        super().__init__()
        self.input_size = input_size
        self.index_dim = index_dim
        self.max_dim = max_dim

    def forward(self, x, indices):
        batch_size = x.shape[0]
        num_indices = indices.shape[0]
        out = torch.empty(num_indices, device=x.device, dtype=x.dtype)
        BLOCK_B = 16
        _index_select_max_kernel[(num_indices,)](
            x, indices, out,
            batch_size, num_indices,
            BLOCK_B=BLOCK_B,
        )
        return out
