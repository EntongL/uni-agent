import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_kernel(emb_ptr, out_ptr, SEQ, emb_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < emb_dim
    acc = tl.zeros([BLOCK], dtype=tl.float16)
    for s in range(SEQ):
        ptr = emb_ptr + (row * SEQ + s) * emb_dim + cols
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float16)
        acc = acc + v
    out_ptr += row * emb_dim
    tl.store(out_ptr + cols, acc, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   K, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < K
    n_mask = offs_n < N
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float16)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        part = tl.dot(a, b, out_dtype=tl.float16).to(tl.float16)
        acc = acc + part
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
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
            gathered = torch.gather(emb, 0, idx2.unsqueeze(1).expand(-1, E))  # [N, E]
            summed = torch.empty(E, device=emb.device, dtype=emb.dtype)
            grid_sum = (1,)
            _sum_kernel[grid_sum](gathered, summed, idx2.shape[0], E,
                                  BLOCK=triton.next_power_of_2(E), num_warps=4)
            B = 1
        else:
            B = x.shape[0]
            SEQ = x.shape[1]
            idx2 = x.reshape(B * SEQ)
            gathered = torch.gather(emb, 0, idx2.unsqueeze(1).expand(-1, E))  # [B*SEQ, E]
            summed = torch.empty(B, E, device=emb.device, dtype=emb.dtype)
            grid_sum = (B,)
            _sum_kernel[grid_sum](gathered, summed, SEQ, E,
                                  BLOCK=triton.next_power_of_2(E), num_warps=4)

        weight = self.linear.weight  # [H, E]
        bias = self.linear.bias      # [H]
        out = torch.empty(B, H, device=emb.device, dtype=emb.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid_lin = (triton.cdiv(B, BLOCK_M), triton.cdiv(H, BLOCK_N))
        _linear_kernel[grid_lin](summed, weight, bias, out, E, H,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                                 num_warps=4)
        if x.dim() == 1:
            return out.reshape(H)
        return out
