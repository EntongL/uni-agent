import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def matvec_kernel(A_ptr, B_ptr, C_ptr, M, K,
                  BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    acc = tl.zeros([BLOCK_M], dtype=A_ptr.dtype.element_ty)

    for start_k in range(0, K, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(B_ptr + offs_k, mask=mask_k, other=0.0)
        acc += tl.sum(a * b[None, :], axis=1)

    tl.store(C_ptr + offs_m, acc, mask=mask_m)


class ModelNew(nn.Module):
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        A = A.contiguous()
        B = B.contiguous()
        M = A.shape[0]
        K = A.shape[1]

        BLOCK_M = 32
        BLOCK_K = 1024

        C = torch.empty(M, 1, device=A.device, dtype=A.dtype)

        grid = (triton.cdiv(M, BLOCK_M),)
        matvec_kernel[grid](A, B, C, M, K,
                            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return C
