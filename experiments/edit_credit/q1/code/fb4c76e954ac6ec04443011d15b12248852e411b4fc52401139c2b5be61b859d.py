import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(x_ptr, y_ptr, out_ptr,
                      seq_length, feature_size, shared_dim,
                      clip_value,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_off = m_start + tl.arange(0, BLOCK_M)
    n_off = n_start + tl.arange(0, BLOCK_N)

    m_mask = m_off < seq_length
    n_mask = n_off < shared_dim

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, feature_size, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < feature_size
        x = tl.load(x_ptr + batch * seq_length * feature_size
                    + m_off[:, None] * feature_size + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
        y = tl.load(y_ptr + batch * feature_size * shared_dim
                    + k_off[:, None] * shared_dim + n_off[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, y)

    out_off = (batch * seq_length * shared_dim
               + m_off[:, None] * shared_dim + n_off[None, :])
    tl.store(out_ptr + out_off, acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        batch_size, seq_length, feature_size = x.shape
        out = torch.empty((batch_size, seq_length, self.shared_dim),
                          device=x.device, dtype=torch.float32)
        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(seq_length, BLOCK_M),
                triton.cdiv(self.shared_dim, BLOCK_N),
                batch_size)
        _clip_bmm_kernel[grid](
            x, y, out,
            seq_length, feature_size, self.shared_dim,
            self.clip_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
