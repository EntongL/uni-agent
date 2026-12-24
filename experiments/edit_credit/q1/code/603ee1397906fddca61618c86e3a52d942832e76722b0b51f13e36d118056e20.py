import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    emb_ptr, idx_ptr, out_ptr,
    num_tokens,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < embedding_dim

    vals = tl.load(emb_ptr + idx * embedding_dim + offs, mask=mask)
    res = vals > 0.5

    out_off = pid * embedding_dim + offs
    tl.store(out_ptr + out_off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding.weight
        idx = x.reshape(-1)
        num_tokens = idx.numel()
        out = torch.empty(
            (num_tokens, self.embedding_dim),
            dtype=torch.bool,
            device=x.device,
        )

        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embed_gt_kernel[(num_tokens,)](
            emb, idx, out, num_tokens, self.embedding_dim, BLOCK_D=BLOCK_D
        )

        return out.view(x.shape + (self.embedding_dim,))
