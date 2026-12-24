import torch
import torch.nn as nn
import torch.nn.functional as F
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
        self.embedding_dict = nn.ModuleDict(
            {
                "embedding": nn.Embedding(
                    num_embeddings,
                    embedding_dim,
                    padding_idx=padding_idx,
                    max_norm=max_norm,
                    norm_type=norm_type,
                    scale_grad_by_freq=scale_grad_by_freq,
                    sparse=sparse,
                )
            }
        )

    def forward(self, x):
        weight = self.embedding_dict["embedding"].weight
        x = x.reshape(-1)
        num_rows = x.numel()
        embedding_dim = weight.shape[1]
        out = torch.empty((num_rows, embedding_dim),
                          dtype=weight.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_gather_kernel[(256,)](
            x,
            weight,
            out,
            num_rows,
            embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
