import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    M,
    N,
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

    idx = tl.load(index_ptr + offs_m, mask=m_mask, other=0)

    # x is [M, N]; gather x[m, idx[m]] for each m in the block
    x_val = tl.load(x_ptr + offs_m * N + idx, mask=m_mask, other=0.0)

    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x_val))

    out_ptr = out_ptr + offs_m * K + offs_k
    tl.store(out_ptr, sp, mask=m_mask & k_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, N = x.shape
        K = index.shape[0]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _index_select_softplus_kernel[grid](
            x, index, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
