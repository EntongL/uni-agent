import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    x_ptr,
    emb_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    """For each token gather its embedding row and store (value > 0.5).

    One program per token.  ``embedding_dim`` is a launch-time Python int, so
    it is a compile constant (like the grid size) and the row stride is a
    constant multiple -- no dynamic pointer indexing on the NPU backend.
    """
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim
    vals = tl.load(emb_ptr + idx * embedding_dim + offs_d, mask=d_mask, other=0.0)
    res = vals > 0.5
    tl.store(out_ptr + row * embedding_dim + offs_d, res, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.block_d = triton.next_power_of_2(embedding_dim)
        # Build the weight exactly like the reference: nn.Embedding's own
        # initialization runs on the device where the module is constructed,
        # so the values are bit-identical to the reference (same device RNG).
        # The operator (gather + threshold) stays in Triton.
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        n_tokens = flat.numel()
        emb_dim = self.embedding_dim
        out = torch.empty((n_tokens, emb_dim), dtype=torch.bool, device=x.device)
        _embed_gt_kernel[(n_tokens,)](
            flat,
            self.embedding.weight,
            out,
            emb_dim,
            BLOCK_D=self.block_d,
        )
        # Reference output shape is x.shape + (embedding_dim,).
        return out.reshape(x.shape + (emb_dim,))
