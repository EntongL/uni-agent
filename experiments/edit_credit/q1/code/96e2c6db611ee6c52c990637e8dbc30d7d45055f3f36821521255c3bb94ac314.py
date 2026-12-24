import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu(x_ptr, w_ptr, b_ptr, out_ptr,
                         M, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M

    idx = tl.load(x_ptr + offs_m, mask=m_mask, other=0)
    onehot = (idx[:, None] == offs_n[None, :])
    onehot = onehot.to(tl.float32)

    w_ptrs = w_ptr + offs_n[:, None] * M + offs_m[None, :]
    w = tl.load(w_ptrs, mask=m_mask[None, :], other=0.0)
    w = w.to(tl.float32)
    acc = tl.sum(tl.trans(w) * onehot, axis=1)

    b = tl.load(b_ptr + offs_n).to(tl.float32)
    acc = acc + b[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.register_buffer("W", torch.empty((embedding_dim, classes), dtype=torch.float32))
        self.register_buffer("b", torch.empty((embedding_dim,), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        N = self.embedding_dim
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _one_hot_linear_relu[grid](x, self.W, self.b, out, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out.view(x.shape[0], N)
