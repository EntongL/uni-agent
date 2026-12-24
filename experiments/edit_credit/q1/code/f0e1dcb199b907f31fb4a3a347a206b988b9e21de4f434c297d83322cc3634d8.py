import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(weight_ptr, idx_ptr, out_ptr, max_norm,
                       num_rows,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < num_rows
    r_safe = tl.where(r_mask, r_offs, 0)
    idx = tl.load(idx_ptr + r_safe, mask=r_mask, other=0)

    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < BLOCK_C
    w_ptrs = weight_ptr + idx[:, None] * BLOCK_C + c_offs[None, :]
    w = tl.load(w_ptrs, mask=(r_mask[:, None] & c_mask[None, :]), other=0.0)
    w = tl.minimum(w, max_norm)
    o_ptrs = out_ptr + r_offs[:, None] * BLOCK_C + c_offs[None, :]
    tl.store(o_ptrs, w, mask=(r_mask[:, None] & c_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = float(max_norm)

    def forward(self, x):
        x = x.reshape(-1)
        num_rows = x.numel()
        emb_dim = self.embedding.embedding_dim
        BLOCK_C = triton.next_power_of_2(max(1, emb_dim))
        BLOCK_R = 1
        weight = self.embedding.weight
        out = torch.empty((num_rows, emb_dim), dtype=weight.dtype, device=x.device)
        _embed_clip_kernel[(num_rows // BLOCK_R,)](
            weight, x, out, self.max_norm,
            num_rows,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out.reshape(x.shape + (emb_dim,))


def get_inputs():
    return [torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)]


def get_init_inputs():
    return [10, 5, 2.0]
