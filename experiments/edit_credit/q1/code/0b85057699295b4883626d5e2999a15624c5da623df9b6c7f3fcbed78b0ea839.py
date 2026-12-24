import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_bmm_kernel(x1_ptr, x2_ptr, out_ptr,
                       batch_size, seq_len, feature_len,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < seq_len
    n_mask = offs_n < seq_len

    x1_base = x1_ptr + b * seq_len * feature_len
    x2_base = x2_ptr + b * feature_len * seq_len

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, feature_len, BLOCK_K):
        k_offs = k + offs_k
        k_mask = k_offs < feature_len
        a = tl.load(x1_base + offs_m[:, None] * feature_len + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        a = tl.floor(a)
        c = tl.load(x2_base + k_offs[:, None] * seq_len + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, c)

    out_base = out_ptr + b * seq_len * seq_len
    tl.store(out_base + offs_m[:, None] * seq_len + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, feature_len = x1.shape
        out = torch.empty((batch_size, seq_len, seq_len),
                          dtype=x1.dtype, device=x1.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 4
        grid = (triton.cdiv(seq_len, BLOCK_M),
                triton.cdiv(seq_len, BLOCK_N),
                batch_size)
        _floor_bmm_kernel[grid](x1, x2, out,
                                batch_size, seq_len, feature_len,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                BLOCK_K=BLOCK_K)
        return out
