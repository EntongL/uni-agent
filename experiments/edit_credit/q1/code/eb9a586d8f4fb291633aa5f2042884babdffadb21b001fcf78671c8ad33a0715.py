import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    E,
    D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    vals = tl.load(weight_ptr + idx * D + offs, mask=mask)
    vals = tl.maximum(vals, clamp_min)
    vals = tl.minimum(vals, clamp_max)
    tl.store(out_ptr + row * D + offs, vals, mask=mask)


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
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        D = self.embedding_dim
        E = weight.shape[0]
        x = x.reshape(-1)
        N = x.shape[0]
        out = torch.empty((N, D), dtype=weight.dtype, device=weight.device)
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_clamp_kernel[(N,)](
            weight,
            x,
            out,
            self.clamp_min,
            self.clamp_max,
            E,
            D,
            BLOCK_D=BLOCK_D,
        )
        return out
