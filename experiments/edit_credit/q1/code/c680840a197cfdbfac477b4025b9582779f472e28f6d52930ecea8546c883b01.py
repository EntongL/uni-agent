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
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    e_mask = offs_e < E
    d_mask = offs_d < D

    idx = tl.load(idx_ptr + offs_e, mask=e_mask, other=0)

    # weight shape [num_embeddings, D]; row = idx, col = offs_d
    w_ptrs = weight_ptr + idx[:, None] * D + offs_d[None, :]
    w = tl.load(w_ptrs, mask=e_mask[:, None] & d_mask[None, :], other=0.0)

    w = tl.maximum(w, clamp_min)
    w = tl.minimum(w, clamp_max)

    out_ptrs = out_ptr + offs_e[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, w, mask=e_mask[:, None] & d_mask[None, :])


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
        self.num_embeddings = num_embeddings

    def forward(self, x):
        weight = self.embedding.weight
        E = x.shape[0]
        D = self.embedding_dim
        out = torch.empty((E, D), dtype=weight.dtype, device=weight.device)

        BLOCK_E = 16
        BLOCK_D = 64
        grid = (triton.cdiv(E, BLOCK_E), triton.cdiv(D, BLOCK_D))
        _embedding_clamp_kernel[grid](
            weight,
            x,
            out,
            self.clamp_min,
            self.clamp_max,
            E,
            D,
            BLOCK_E=BLOCK_E,
            BLOCK_D=BLOCK_D,
        )
        return out
