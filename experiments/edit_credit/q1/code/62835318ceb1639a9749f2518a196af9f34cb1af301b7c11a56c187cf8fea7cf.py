import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clampmin_kernel(
    emb_ptr,          # *fp32 weight [num_embeddings, embedding_dim]
    idx_ptr,          # *i64  x [batch_size]
    out_ptr,          # *fp32 out [batch_size, embedding_dim]
    min_value,        # fp32 scalar
    embedding_dim,    # i32
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)                      # embedding row to gather
    erow = idx.to(tl.int32)
    base = emb_ptr + erow * embedding_dim

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < embedding_dim

    vec = tl.load(base + offs_e, mask=mask_e, other=0.0)
    vec = tl.maximum(vec, min_value)                  # clamp_min(x, min_value)

    out_base = out_ptr + row * embedding_dim
    tl.store(out_base + offs_e, vec, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, min_value, padding_idx):
        super().__init__()
        # Mirror reference parameter structure/name/init EXACTLY so evaluator state
        # transfer (load_state_dict by name 'embedding.weight') and normal(0,1) init match.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim,
                                      padding_idx=padding_idx)
        self._embedding_dim_i = int(embedding_dim)
        self._min_value_f = float(min_value)

    def forward(self, x):
        weight = self.embedding.weight                 # [num_embeddings, embedding_dim] fp32
        embedding_dim = self._embedding_dim_i
        batch_size = x.shape[0]
        out = torch.empty((batch_size, embedding_dim), device=x.device,
                          dtype=weight.dtype)
        BLOCK_E = triton.next_power_of_2(embedding_dim)
        _embedding_clampmin_kernel[(batch_size,)](
            weight, x, out, self._min_value_f, embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out
