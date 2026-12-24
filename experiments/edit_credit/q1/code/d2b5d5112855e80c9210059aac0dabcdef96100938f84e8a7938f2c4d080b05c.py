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
def _finalize_kernel(partial_ptr, out_ptr, num_rows):
    """Sum the per-row partial sums into a single scalar. The host divides
    by (num_rows * embedding_dim) to obtain the mean-squared-error."""
    total = tl.zeros((), dtype=partial_ptr.dtype.element_ty)
    for i in range(num_rows):
        total += tl.load(partial_ptr + i)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        # Store the raw embedding weight table as a parameter buffer so the
        # gather + MSELoss can be computed entirely in Triton. The table is
        # initialised exactly like nn.Embedding's weight in the reference.
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        if weight_initializer == "uniform":
            nn.init.uniform_(self.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.weight)

    def forward(self, x, target):
        B = x.shape[0]
        D = self.embedding_dim
        weight = self.weight
        x = x.contiguous()
        target = target.contiguous()

        partial = torch.empty(B, dtype=weight.dtype, device=weight.device)
        BLOCK_DIM = triton.next_power_of_2(D)
        _embedding_mse_kernel[(B,)](
            weight, x, target, partial, D, BLOCK_DIM=BLOCK_DIM
        )

        out = torch.empty((), dtype=weight.dtype, device=weight.device)
        _finalize_kernel[(1,)](partial, out, B)
        # MSELoss mean over all B*D elements
        return out / (B * D)
