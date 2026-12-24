import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_linear_kernel(
    idx_ptr, emb_ptr, w_ptr, b_ptr, out_ptr,
    seq_len, emb_dim, in_dim, out_dim,
    BLOCK_N: tl.constexpr, BLOCK_IN: tl.constexpr,
):
    row = tl.program_id(0)
    n_block = tl.program_id(1)

    n_off = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < out_dim

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb in range(0, in_dim, BLOCK_IN):
        k_off = kb + tl.arange(0, BLOCK_IN)
        k_mask = k_off < in_dim

        # combined[row, k] = sum_s emb[idx[row, s], k]  for this k-block
        c = tl.zeros((BLOCK_IN,), dtype=tl.float32)
        for s in range(0, seq_len, 1):
            idx = tl.load(idx_ptr + row * seq_len + s)
            ev = tl.load(emb_ptr + idx.to(tl.int64) * emb_dim + k_off,
                         mask=k_mask, other=0.0)
            c += ev

        # w is [out_dim, in_dim]; load [BLOCK_N, BLOCK_IN] tile
        w = tl.load(w_ptr + n_off[:, None] * in_dim + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(w * c[None, :], axis=1)

    bias = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
    acc += bias

    tl.store(out_ptr + row * out_dim + n_off,
             acc.to(out_ptr.dtype.element_ty), mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self._input_dim = input_dim
        self._embedding_dim = embedding_dim
        self._hidden_dim = hidden_dim

    def forward(self, x):
        idx = x
        emb = self.embedding.weight  # [input_dim, embedding_dim]
        seq_len = idx.shape[-1]
        batch = idx.numel() // seq_len

        emb_dim = self._embedding_dim
        hidden_dim = self._hidden_dim
        in_dim = self._input_dim

        dtype = emb.dtype
        device = idx.device
        out = torch.empty((batch, hidden_dim), device=device, dtype=dtype)

        BLOCK_N = 32
        BLOCK_IN = 32
        grid = (batch, triton.cdiv(hidden_dim, BLOCK_N))
        _embed_linear_kernel[grid](
            idx, emb, self.linear.weight, self.linear.bias, out,
            seq_len, emb_dim, in_dim, hidden_dim,
            BLOCK_N=BLOCK_N, BLOCK_IN=BLOCK_IN,
        )
        return out
