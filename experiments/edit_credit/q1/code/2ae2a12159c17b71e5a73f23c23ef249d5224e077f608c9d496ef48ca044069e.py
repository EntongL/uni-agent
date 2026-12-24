import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    emb_ptr,      # *f32  [num_embeddings, embedding_dim]
    idx_ptr,      # *i64  [N]
    out_ptr,      # *i1   [N, embedding_dim]
    embedding_dim,
    N,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_DIM)
    mask = offs_d < embedding_dim
    idx = tl.load(idx_ptr + row)
    vals = tl.load(emb_ptr + idx * embedding_dim + offs_d, mask=mask, other=0.0)
    res = vals > 0.5
    tl.store(out_ptr + row * embedding_dim + offs_d, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        bound = 1.0 / (embedding_dim ** 0.5)
        emb = torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        emb.uniform_(-bound, bound)
        if padding_idx is not None:
            emb[padding_idx].zero_()
        self.register_buffer("emb", emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.emb.device
        x = x.to(dev).reshape(-1)
        N = x.numel()
        D = self.embedding_dim
        out = torch.empty((N, D), dtype=torch.bool, device=dev)
        BLOCK_DIM = triton.next_power_of_2(D)
        _embed_gt_kernel[(N,)](
            self.emb, x, out,
            D, N,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out.reshape(x.shape + (D,))


class Model(nn.Module):
    """Wrapper used to probe the reference ModelNew's weight matrix."""

    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.model_new = ModelNew(num_embeddings, embedding_dim, padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (num_embeddings, embedding_dim). Return the (bool) lookup of each
        # row id so that probing ids 0..num_embeddings-1 recovers the weight.
        ids = torch.arange(self.num_embeddings, device=x.device)
        return self.model_new(ids)
