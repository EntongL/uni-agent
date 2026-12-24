import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    weight_ptr,   # *fp32 [num_embeddings, embedding_dim]
    idx_ptr,      # *i64 [batch, seq]  (flattened to batch*seq rows)
    out_ptr,      # *i8  [batch, seq, embedding_dim]
    E,            # embedding_dim
    NROWS,        # batch * seq
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    idx = tl.load(idx_ptr + row)          # token id for this row
    src = weight_ptr + idx * E + offs_e
    vals = tl.load(src, mask=mask_e, other=0.0)
    res = vals > 0.5
    tl.store(out_ptr + row * E + offs_e, res.to(tl.int8), mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        E = self.embedding_dim
        rows = x.numel()
        out = torch.empty(rows, E, dtype=torch.bool, device=x.device)

        BLOCK_E = triton.next_power_of_2(E)
        _embedding_gt_kernel[(rows,)](
            self.embedding.weight,
            x,
            out,
            E,
            rows,
            BLOCK_E=BLOCK_E,
        )
        return out.view(x.shape + (E,))
