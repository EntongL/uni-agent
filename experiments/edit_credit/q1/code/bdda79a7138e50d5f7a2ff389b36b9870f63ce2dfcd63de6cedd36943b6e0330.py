import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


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
        self.embedding = nn.Embedding(
            emb_num_embeddings,
            emb_dim,
            padding_idx=emb_padding_idx,
            max_norm=emb_max_norm,
            norm_type=emb_norm_type,
            scale_grad_by_freq=emb_scale_grad_by_freq,
            sparse=emb_sparse,
        )

    def forward(self, x):
        emb = self.embedding(x)
        out = torch.empty_like(emb)
        n_elements = emb.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_kernel[grid](emb, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
