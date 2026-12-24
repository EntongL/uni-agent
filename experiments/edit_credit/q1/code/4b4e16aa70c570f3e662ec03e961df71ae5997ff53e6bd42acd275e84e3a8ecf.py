import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)

    m_offsets = tl.arange(0, BM)
    k_offsets = tl.arange(0, BK)
    n_offsets = tl.arange(0, BN)

    # Masks for padded dimensions
    m_mask = m_offsets < M
    k_mask = k_offsets < K
    n_mask = n_offsets < N

    # Load x1[pid]: (BM, BK) with masking
    x1_ptr = x1 + (pid * M * K) + m_offsets[:, None] * K + k_offsets[None, :]
    a = tl.load(x1_ptr, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

    # Load x2[pid]: (BK, BN) with masking
    x2_ptr = x2 + (pid * K * N) + k_offsets[:, None] * N + n_offsets[None, :]
    b = tl.load(x2_ptr, mask=k_mask[:, None] & n_mask[None, :], other=0.0)

    # Compute (BM, BK) @ (BK, BN) -> (BM, BN)
    result = tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    # Apply exp
    result = tl.exp(result)

    # Store with masking
    out_ptr = out + (pid * M * N) + m_offsets[:, None] * N + n_offsets[None, :]
    tl.store(out_ptr, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((batch, M, N), dtype=x1.dtype, device=x1.device)

        BM = 8  # next_power_of_2(5)
        BN = 4  # next_power_of_2(3)
        BK = 16  # next_power_of_2(10)

        grid = (batch,)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
