import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(
    A_ptr, B_ptr, C_ptr,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    B, M, N, K,
    num_m_blocks, num_n_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    num_tiles = num_m_blocks * num_n_blocks

    for tile_id in range(pid, num_tiles, nprog):
        pid_m = tile_id // num_n_blocks
        pid_n = tile_id % num_n_blocks

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        m_mask = offs_m < M
        n_mask = offs_n < N

        for b in range(0, B):
            a_ptrs = A_ptr + b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = B_ptr + b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                    bmat = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                else:
                    k_mask = offs_k < K - k * BLOCK_K
                    a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    bmat = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc += tl.dot(a, bmat)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk

            c_ptrs = C_ptr + b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        batch_size, M, K = A.shape
        _, _, N = B.shape

        A = A.contiguous()
        B = B.contiguous()
        C = torch.empty((batch_size, M, N), device=A.device, dtype=A.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        EVEN_K = (K % BLOCK_K) == 0

        num_m_blocks = triton.cdiv(M, BLOCK_M)
        num_n_blocks = triton.cdiv(N, BLOCK_N)

        grid = (256,)
        _bmm_kernel[grid](
            A, B, C,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            batch_size, M, N, K,
            num_m_blocks, num_n_blocks,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            EVEN_K=EVEN_K,
            num_warps=4,
            num_stages=3,
        )
        return C
