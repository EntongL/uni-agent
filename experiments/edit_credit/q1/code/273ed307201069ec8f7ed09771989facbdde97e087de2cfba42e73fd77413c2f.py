import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N, M, K,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x: [N, M, K]. sum over dim=2 (K) -> [N, M]
    # softmax over last dim (M), then tril -> [N, M]
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_M)
    m_mask = col < M
    # out[row, col] = sum_k x[row, col, k]
    s = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        block = tl.load(
            x_ptr + (row * M + col[:, None]) * K + k_off[None, :],
            mask=m_mask[:, None] & k_mask[None, :], other=0.0,
        )
        s += tl.sum(block, axis=1)
    # softmax over M
    m = tl.max(s, axis=0)
    e = tl.exp(s - m)
    denom = tl.sum(e, axis=0)
    result = e / denom
    # tril: zero out where col > row
    result = tl.where(col <= row, result, 0.0)
    tl.store(out_ptr + row * M + col, result, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        M = shape[1]
        K = shape[2]
        out = torch.empty((N, M), dtype=torch.float32, device=x.device)
        BLOCK_M = 32
        BLOCK_K = 64
        grid = (N,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, M, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
