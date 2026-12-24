import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, idx_ptr, target_ptr, out_ptr,
                          num_rows, inv_count, embedding_dim,
                          BLOCK_DIM: tl.constexpr):
    """Single fused kernel for Embedding + MSELoss(mean).

    Grid = (num_rows,). Every program loads the row index it is responsible
    for and, in a strided loop over the remaining rows, accumulates the
    squared difference against the target row. Program 0 (which sees all
    rows) writes the total / (num_rows * embedding_dim) to out_ptr; the
    other programs accumulate the same value and return without storing.
    The kernel is launched exactly once per forward.
    """
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)

    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim

    base = idx * embedding_dim
    emb = tl.load(weight_ptr + base + offs, mask=mask)
    tgt = tl.load(target_ptr + row * embedding_dim + offs, mask=mask)
    diff = emb - tgt
    total = tl.sum(diff * diff)

    # Strided reduction over the remaining rows so program 0 covers all rows.
    for r in range(1, num_rows):
        r2 = (row + r) % num_rows
        i2 = tl.load(idx_ptr + r2)
        e2 = tl.load(weight_ptr + i2 * embedding_dim + offs, mask=mask)
        t2 = tl.load(target_ptr + r2 * embedding_dim + offs, mask=mask)
        d2 = e2 - t2
        total += tl.sum(d2 * d2)

    if row == 0:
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

        out = torch.empty((), dtype=weight.dtype, device=weight.device)
        BLOCK_DIM = triton.next_power_of_2(D)
        inv_count = 1.0 / (B * D)
        _embedding_mse_kernel[(B,)](
            weight, x, target, out, B, inv_count, D, BLOCK_DIM=BLOCK_DIM
        )
        return out
