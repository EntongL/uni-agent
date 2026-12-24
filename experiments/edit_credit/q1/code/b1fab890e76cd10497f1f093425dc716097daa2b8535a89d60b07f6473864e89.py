import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    E,          # embedding_dim
    total,      # total number of indices (flattened)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    # Gather rows: each index selects a row of E elements
    row_base = idx * E
    col = tl.arange(0, E)
    val = tl.load(emb_ptr + row_base[:, None] + col[None, :])
    res = (val > 0.5)
    tl.store(out_ptr + offs[:, None] * E + col[None, :], res, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        # Build the embedding table as a plain buffer, matching nn.Embedding init.
        weight = torch.empty((num_embeddings, embedding_dim),
                             device='cpu', dtype=torch.float32)
        nn.init.uniform_(weight, -1.0, 1.0)
        if padding_idx is not None:
            weight[padding_idx].zero_()
        self.register_buffer('weight', weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        device = x.device
        if weight.device != device:
            weight = weight.to(device)
            self.weight = weight
        x = x.contiguous()
        total = x.numel()
        E = self.embedding_dim
        out = torch.empty((x.shape[0], x.shape[1], E), device=x.device, dtype=torch.bool)
        BLOCK = 64
        grid = (triton.cdiv(total, BLOCK),)
        _embedding_gt_kernel[grid](
            weight, x, out, E, total, BLOCK=BLOCK
        )
        return out
