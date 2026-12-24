import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(
    weight_ptr, idx_ptr, target_ptr, out_ptr,
    embedding_dim: tl.constexpr, batch_size: tl.constexpr,
    BLOCK_EMB: tl.constexpr,
):
    # each program handles one batch element
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    emb_idx = tl.arange(0, BLOCK_EMB)
    mask = emb_idx < embedding_dim
    w = tl.load(weight_ptr + idx * embedding_dim + emb_idx, mask=mask, other=0.)
    tgt = tl.load(target_ptr + row * embedding_dim + emb_idx, mask=mask, other=0.)
    diff = w - tgt
    loss = tl.sum(diff * diff) / embedding_dim
    tl.store(out_ptr + row, loss)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        weight = self.embedding.weight
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty(batch_size, device=weight.device, dtype=weight.dtype)
        block = triton.next_power_of_2(embedding_dim)
        _embedding_mse_kernel[batch_size](weight, x, target, out,
                                          embedding_dim=embedding_dim,
                                          batch_size=batch_size,
                                          BLOCK_EMB=block)
        loss = out.mean()
        return loss
