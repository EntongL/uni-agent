import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr,          # [M, C]  input
    index_ptr,      # [K]     integer index tensor (self.index)
    out_ptr,        # [M, K]  output
    M,
    C,              # full input width (even)
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    k_mask = offs_k < K

    idx = tl.load(index_ptr + offs_k, mask=k_mask, other=0)

    half = C // 2
    col_a = idx
    col_b = idx + half

    a = tl.load(x_ptr + offs_m[:, None] * C + col_a[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    b = tl.load(x_ptr + offs_m[:, None] * C + col_b[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)

    sig = tl.sigmoid(b)
    val = a * sig

    tl.store(out_ptr + offs_m[:, None] * K + idx[None, :], val,
             mask=m_mask[:, None] & k_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        M, C = x.shape
        K = self.index.shape[0]
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        self.index = self.index.to(x.device)

        BLOCK_M = 16
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _glu_index_select_kernel[grid](
            x, self.index, out,
            M, C, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
