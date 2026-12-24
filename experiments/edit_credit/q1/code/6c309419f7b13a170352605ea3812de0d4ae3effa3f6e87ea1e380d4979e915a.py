import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    num_rows,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    # Fixed grid of 256 programs; loop over index rows with tl.num_programs(0).
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for row in range(pid, num_rows, num_progs):
        idx = tl.load(idx_ptr + row)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < embedding_dim
        vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask)
        tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, max_norm,
                 norm_type, scale_grad_by_freq, sparse):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )

    def forward(self, x):
        x = x.reshape(-1)
        num_rows = x.numel()
        embedding_dim = self.embedding_dim
        out = torch.empty((num_rows, embedding_dim),
                          dtype=self.weight.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_gather_kernel[(256,)](
            x,
            self.weight,
            out,
            num_rows,
            embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
