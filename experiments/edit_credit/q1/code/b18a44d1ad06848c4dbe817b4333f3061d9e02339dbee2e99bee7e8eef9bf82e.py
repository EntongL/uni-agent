import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(
    x_ptr,
    idx_ptr,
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

    # idx[k] = index[k] for each column k in the block.
    # index_select(x, dim=1, index): out[m, k] = x[m, index[k]].
    # The gather index varies with the COLUMN k, not the row m.
    idx = tl.load(idx_ptr + offs_k, mask=k_mask, other=0.0).to(tl.int32)

    # 2-D gather: x_val[m, k] = x[m, idx[k]]
    x_val = tl.load(
        x_ptr + offs_m[:, None] * N + idx[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    )

    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x_val))

    out_off = offs_m[:, None] * K + offs_k[None, :]
    out_mask = m_mask[:, None] & k_mask[None, :]
    tl.store(out_ptr + out_off, sp, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, N = x.shape
        K = index.shape[0]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        # 1-D contiguous float32 copy of the index tensor for a clean vector load.
        idx1d = index.reshape(-1).contiguous().float()

        BLOCK_M = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _index_select_softplus_kernel[grid](
            x, idx1d, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
