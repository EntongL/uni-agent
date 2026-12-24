import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_kernel(
    x_ptr, w_ptr, out_ptr,
    n_elem,
    emb_dim,
    num_emb,
    BLOCK_X: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_d = tl.program_id(1)

    x_off = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    x_mask = x_off < n_elem
    d_mask = d_off < emb_dim

    x_val = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    s = tl.where(x_val > 0, 1, tl.where(x_val < 0, -1, 0))
    s = tl.where(s < 0, s + num_emb, s)
    s = s.to(tl.int64)

    s2d = s[:, None]
    d2d = d_off[None, :]
    w_idx = s2d * emb_dim + d2d

    mask2d = x_mask[:, None] & d_mask[None, :]
    w_val = tl.load(w_ptr + w_idx, mask=mask2d, other=0.0)

    out_idx = x_off[:, None] * emb_dim + d2d
    tl.store(out_ptr + out_idx, w_val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._emb_dim = embedding_dim
        self._num_emb = vocab_size

    def forward(self, x):
        w = self.embedding.weight
        emb_dim = w.shape[1]
        num_emb = w.shape[0]
        x_flat = x.contiguous()
        n_elem = x_flat.numel()
        out_shape = tuple(x.shape) + (emb_dim,)
        out = torch.empty(out_shape, device=x.device, dtype=w.dtype)
        out_flat = out.view(-1, emb_dim)

        if n_elem == 0:
            return out

        BLOCK_D = 64
        if emb_dim <= BLOCK_D:
            BLOCK_D = triton.next_power_of_2(max(1, emb_dim))
        BLOCK_X = 32

        grid_x = triton.cdiv(n_elem, BLOCK_X)
        grid_d = triton.cdiv(emb_dim, BLOCK_D)
        _sign_embed_kernel[(grid_x, grid_d)](
            x_flat, w, out_flat,
            n_elem, emb_dim, num_emb,
            BLOCK_X=BLOCK_X, BLOCK_D=BLOCK_D,
        )
        return out
