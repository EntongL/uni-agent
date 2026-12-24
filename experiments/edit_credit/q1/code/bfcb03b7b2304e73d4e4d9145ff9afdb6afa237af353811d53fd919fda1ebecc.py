import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sum_kernel(
    idx_ptr, emb_ptr, out_ptr,
    seq_len, emb_dim,
    BLOCK_SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr,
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

    tl.store(out_ptr + row * emb_dim + dim_off, acc.to(out_ptr.dtype.element_ty), mask=dim_mask)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    emb_dim, hidden_dim,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m % emb_dim, BLOCK_M), BLOCK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n % hidden_dim, BLOCK_N), BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, emb_dim, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + offs_m[:, None] * emb_dim + offs_k[None, :],
                    mask=(offs_k[None, :] < emb_dim), other=0.0)
        # w is [hidden, in], load transposed tile [BLOCK_K, BLOCK_N]
        b = tl.load(w_ptr + offs_n[None, :] * emb_dim + offs_k[:, None],
                    mask=(offs_k[:, None] < emb_dim), other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    tl.store(out_ptr + offs_m[:, None] * hidden_dim + offs_n[None, :],
             acc.to(out_ptr.dtype.element_ty))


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
        combined = torch.empty((batch, emb_dim), device=idx.device, dtype=dtype)

        BLOCK_SEQ = 1
        BLOCK_DIM = 128
        grid_sum = (batch, triton.cdiv(emb_dim, BLOCK_DIM))
        _embedding_sum_kernel[grid_sum](
            idx, emb, combined,
            seq_len, emb_dim,
            BLOCK_SEQ=BLOCK_SEQ, BLOCK_DIM=BLOCK_DIM,
        )

        out = torch.empty((batch, hidden_dim), device=idx.device, dtype=dtype)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 16
        grid_lin = (triton.cdiv(batch, BLOCK_M), triton.cdiv(hidden_dim, BLOCK_N))
        _linear_kernel[grid_lin](
            combined, self.linear.weight, self.linear.bias, out,
            emb_dim, hidden_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
