import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    X, ELS, OUT,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x_mask = mask_m[:, None] & mask_n[None, :]
    x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # x == 1
    eq_one = (x_tile == 1.0)

    # isin: for each element in x_tile, check if it matches any element in ELS
    # ELS has K elements. We loop over K in blocks of BLOCK_K.
    # For each k-block, load els block and check equality with each x element.
    # Result: isin_tile[m,n] = OR over all k of (x[m,n] == els[k])

    # We need to compute: for each (m,n) in the tile, does x[m,n] equal any els[k]?
    # Approach: iterate over k in blocks. For each block of K, load els[BLOCK_K],
    # then for each x element check if it equals any in that block.
    # This is a broadcast: x_tile is (BLOCK_M, BLOCK_N), els_blk is (BLOCK_K,)
    # We need OR over k of (x_tile[:, :, None] == els_blk[None, None, :])
    # That's (BLOCK_M, BLOCK_N, BLOCK_K) which might be large.
    # Alternative: for each k in the block, check x_tile == els[k] and OR accumulate.

    isin_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        els_blk = tl.load(ELS + offs_k, mask=k_mask, other=0.0)
        # els_blk is (BLOCK_K,)
        # x_tile is (BLOCK_M, BLOCK_N)
        # Compare: x_tile[:, :, None] == els_blk[None, None, :] -> (BLOCK_M, BLOCK_N, BLOCK_K)
        # Then reduce over last dim
        cmp = (x_tile[:, :, None] == els_blk[None, None, :])
        # reduce OR over K dim
        isin_blk = tl.max(cmp.to(tl.int1).to(tl.int32), 2).to(tl.int1)
        isin_acc = isin_acc | isin_blk

    result = eq_one & isin_acc
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        M, N = x.shape
        K = self.elements.shape[0]

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32
        # Keep BLOCK_K small to limit (BLOCK_M, BLOCK_N, BLOCK_K) intermediate
        # 32*32*8 = 8192 elements, fine
        BLOCK_K = 8

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_logical_and_kernel[grid](
            x, self.elements, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
