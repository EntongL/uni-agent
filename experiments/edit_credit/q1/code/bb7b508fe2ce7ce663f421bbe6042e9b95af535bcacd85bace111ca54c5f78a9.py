import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    n_rows,
    emb_dim,
    clamp_min,
    clamp_max,
    BLOCK_EMB: tl.constexpr,
):
    row = tl.program_id(0)
    emb_offs = tl.arange(0, BLOCK_EMB)
    mask_e = emb_offs < emb_dim

    idx = tl.load(idx_ptr + row)

    # source row in weight for this index
    src_base = idx.to(tl.int64) * emb_dim
    w_ptrs = weight_ptr + src_base + emb_offs
    vals = tl.load(w_ptrs, mask=mask_e)

    vals = tl.maximum(vals, clamp_min)
    vals = tl.minimum(vals, clamp_max)

    out_base = row.to(tl.int64) * emb_dim
    o_ptrs = out_ptr + out_base + emb_offs
    tl.store(o_ptrs, vals, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_embeddings,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
        clamp_min,
        clamp_max,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings,
            embedding_dim,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        weight = self.embedding.weight
        emb_dim = self.embedding_dim
        n_rows = x.shape[0]
        out = torch.empty((n_rows, emb_dim), device=x.device, dtype=weight.dtype)

        BLOCK_EMB = triton.next_power_of_2(emb_dim)
        _embedding_clamp_kernel[(n_rows,)](
            x,
            weight,
            out,
            n_rows,
            emb_dim,
            self.clamp_min,
            self.clamp_max,
            BLOCK_EMB=BLOCK_EMB,
        )
        return out
