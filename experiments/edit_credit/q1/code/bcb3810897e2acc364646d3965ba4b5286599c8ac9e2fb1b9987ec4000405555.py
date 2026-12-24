import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sum_kernel(
    idx_ptr, emb_ptr, out_ptr,
    seq_len, emb_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    dim = tl.program_id(1)

    dim_off = dim * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    dim_mask = dim_off < emb_dim

    acc = tl.zeros((BLOCK_DIM,), dtype=tl.float32)
    for s in range(seq_len):
        idx = tl.load(idx_ptr + row * seq_len + s)
        ptr = emb_ptr + idx.to(tl.int64) * emb_dim + dim_off
        val = tl.load(ptr, mask=dim_mask, other=0.0)
        acc += val

    tl.store(out_ptr + row * emb_dim + dim_off,
             acc.to(out_ptr.dtype.element_ty), mask=dim_mask)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_dim, out_dim,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    n_block = tl.program_id(1)

    n_off = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < out_dim

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, in_dim, BLOCK_K):
        k_off = k + tl.arange(0, BLOCK_K)
        k_mask = k_off < in_dim
        x = tl.load(x_ptr + row * in_dim + k_off, mask=k_mask, other=0.0)
        # w is [out_dim, in_dim]; gather the per-column dot product
        w = tl.load(w_ptr + n_off[:, None] * in_dim + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(w * x[None, :], axis=1)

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
        combined = torch.empty((batch, emb_dim), device=device, dtype=dtype)

        BLOCK_DIM = 128
        grid_sum = (batch, triton.cdiv(emb_dim, BLOCK_DIM))
        _embedding_sum_kernel[grid_sum](
            idx, emb, combined,
            seq_len, emb_dim,
            BLOCK_DIM=BLOCK_DIM,
        )

        out = torch.empty((batch, hidden_dim), device=device, dtype=dtype)
        BLOCK_N = 32
        BLOCK_K = 32
        grid_lin = (batch, triton.cdiv(hidden_dim, BLOCK_N))
        _linear_kernel[grid_lin](
            combined, self.linear.weight, self.linear.bias, out,
            batch, in_dim, hidden_dim,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
