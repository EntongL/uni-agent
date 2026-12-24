import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(x_ptr, oh_ptr,
                    num_classes, B,
                    BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    row = x_ptr + pid
    idx = tl.load(row)
    c0 = pid * num_classes
    offs = tl.arange(0, BLOCK_C)
    vals = tl.where(offs == idx, 1.0, 0.0)
    tl.store(oh_ptr + c0 + offs, vals)


@triton.jit
def _emb_kernel(oh_ptr, w_ptr, b_ptr, out_ptr,
                M, N,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, M, BK):
        a = tl.load(oh_ptr + offs_m[:, None] * N + (offs_k[None, :]))
        b = tl.load(w_ptr + offs_n[None, :] * M + offs_k[:, None])
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(embedding_dim, classes, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(embedding_dim, dtype=torch.float32))

    def forward(self, x):
        device = x.device
        B = x.shape[0]
        N = self.classes
        M = self.embedding_dim
        x_idx = x.long().contiguous()
        oh = torch.empty((B, N), device=device, dtype=torch.float32)
        one_hot_block = max(triton.next_power_of_2(N), 16)
        _one_hot_kernel[(B,)](x_idx, oh, N, B, BLOCK_C=one_hot_block)
        out = torch.empty((B, M), device=device, dtype=torch.float32)
        BM = max(16, min(64, triton.next_power_of_2(B)))
        BN = 64
        BK = max(16, triton.next_power_of_2(N))
        grid = (B // BM, M // BN)
        _emb_kernel[grid](oh, self.weight, self.bias, out, M, N,
                          BM=BM, BN=BN, BK=BK)
        return out
