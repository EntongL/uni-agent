import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    emb_dim,
    x_numel,
    BLOCK_X: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    x_start = pid * BLOCK_X
    x_off = x_start + tl.arange(0, BLOCK_X)
    x_mask = x_off < x_numel
    idx = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < emb_dim
    rows = weight_ptr + idx[:, None] * emb_dim + d_off[None, :]
    mask = x_mask[:, None] & d_mask[None, :]
    vals = tl.load(rows, mask=mask, other=0.0)
    result = tl.math.tanh(vals)
    tl.store(out_ptr + x_off[:, None] * emb_dim + d_off[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        emb_dim,
        emb_num_embeddings,
        emb_padding_idx,
        emb_max_norm,
        emb_norm_type,
        emb_scale_grad_by_freq,
        emb_sparse,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.emb_num_embeddings = emb_num_embeddings
        self.register_buffer(
            "embedding",
            torch.randn(emb_num_embeddings, emb_dim) * 0.02,
        )

    def forward(self, x):
        weight = self.embedding
        out = torch.empty(
            (x.shape[0], x.shape[1], self.emb_dim),
            dtype=weight.dtype,
            device=x.device,
        )
        x_numel = x.numel()
        BLOCK_X = 32
        BLOCK_D = 64
        grid = (triton.cdiv(x_numel, BLOCK_X),)
        _embedding_tanh_kernel[grid](
            x,
            weight,
            out,
            self.emb_dim,
            x_numel,
            BLOCK_X=BLOCK_X,
            BLOCK_D=BLOCK_D,
        )
        return out
