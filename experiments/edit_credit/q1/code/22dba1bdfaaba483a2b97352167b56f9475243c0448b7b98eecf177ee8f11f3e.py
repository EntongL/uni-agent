import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, idx_ptr, target_ptr, out_ptr,
                          embedding_dim,
                          BLOCK_DIM: tl.constexpr):
    """One program per batch row: gather the embedding row for the index,
    load the target row, accumulate the sum of squared differences, and
    write that partial (sum over dims) into out_ptr[row]."""
    row = tl.program_id(0)

    idx = tl.load(idx_ptr + row)
    base = idx * embedding_dim

    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim

    emb = tl.load(weight_ptr + base + offs, mask=mask)
    tgt = tl.load(target_ptr + row * embedding_dim + offs, mask=mask)

    diff = emb - tgt
    sq = tl.sum(diff * diff)
    tl.store(out_ptr + row, sq)


@triton.jit
def _finalize_kernel(partial_ptr, out_ptr, num_rows, inv_count):
    """Sum the per-row partial sums and scale by 1/(num_rows*embedding_dim)
    to produce the mean-squared-error scalar."""
    total = tl.zeros((), dtype=partial_ptr.dtype.element_ty)
    for i in range(num_rows):
        total += tl.load(partial_ptr + i)
    tl.store(out_ptr, total * inv_count)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        emb = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(emb.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(emb.weight)
        self._weight = emb.weight
        self.embedding_dim = embedding_dim

    def forward(self, x, target):
        B = x.shape[0]
        D = self.embedding_dim
        weight = self._weight
        x = x.contiguous()
        target = target.contiguous()

        partial = torch.empty(B, dtype=weight.dtype, device=weight.device)
        BLOCK_DIM = triton.next_power_of_2(D)
        _embedding_mse_kernel[(B,)](
            weight, x, target, partial, D, BLOCK_DIM=BLOCK_DIM
        )

        out = torch.empty((), dtype=weight.dtype, device=weight.device)
        inv_count = 1.0 / (B * D)
        _finalize_kernel[(1,)](partial, out, B, inv_count)
        return out
