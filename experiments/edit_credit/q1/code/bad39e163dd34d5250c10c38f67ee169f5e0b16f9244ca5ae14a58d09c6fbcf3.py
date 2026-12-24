import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(idx_ptr, emb_ptr, out_ptr, N, E, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    idx = tl.load(idx_ptr + n)
    cols = tl.arange(0, BLOCK)
    mask = cols < E
    v = tl.load(emb_ptr + idx * E + cols, mask=mask, other=0.0)
    tl.store(out_ptr + n * E + cols, v, mask=mask)


@triton.jit
def _sum_kernel(emb_ptr, out_ptr, SEQ, emb_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < emb_dim
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in range(SEQ):
        ptr = emb_ptr + (row * SEQ + s) * emb_dim + cols
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        acc = acc + v
    out_ptr += row * emb_dim
    tl.store(out_ptr + cols, acc.to(tl.float16), mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, K, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in range(0, K):
        xk = tl.load(x_ptr + offs_m * K + k, mask=m_mask, other=0.0).to(tl.float32)
        wk = tl.load(w_ptr + offs_n * K + k, mask=n_mask, other=0.0).to(tl.float32)
        acc += xk[:, None] * wk[None, :]
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    out_ptr += offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        emb = self.embedding.weight  # [input_dim, E]
        E = self.embedding_dim
        H = self.hidden_dim

        if x.dim() == 1:
            # Mirror reference: x.sum(dim=1) on a 1-D tensor collapses the last dim.
            idx2 = x.reshape(-1)
            N = idx2.shape[0]
            gathered = torch.empty(N, E, device=emb.device, dtype=emb.dtype)
            _gather_kernel[(N,)](idx2, emb, gathered, N, E,
                                 BLOCK=triton.next_power_of_2(E), num_warps=4)
            summed = torch.empty(E, device=emb.device, dtype=emb.dtype)
            _sum_kernel[(1,)](gathered, summed, N, E,
                              BLOCK=triton.next_power_of_2(E), num_warps=4)
            B = 1
        else:
            B = x.shape[0]
            SEQ = x.shape[1]
            idx2 = x.reshape(B * SEQ)
            gathered = torch.empty(B * SEQ, E, device=emb.device, dtype=emb.dtype)
            _gather_kernel[(B * SEQ,)](idx2, emb, gathered, B * SEQ, E,
                                       BLOCK=triton.next_power_of_2(E), num_warps=4)
            summed = torch.empty(B, E, device=emb.device, dtype=emb.dtype)
            _sum_kernel[(B,)](gathered, summed, SEQ, E,
                              BLOCK=triton.next_power_of_2(E), num_warps=4)

        weight = self.linear.weight  # [H, E]
        bias = self.linear.bias      # [H]
        out = torch.empty(B, H, device=emb.device, dtype=emb.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid_lin = (triton.cdiv(B, BLOCK_M), triton.cdiv(H, BLOCK_N))
        _linear_kernel[grid_lin](summed, weight, bias, out, B, E, H,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4)
        if x.dim() == 1:
            return out.reshape(H)
        return out
