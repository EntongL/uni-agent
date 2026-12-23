import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def matvec_kernel(A_ptr, B_ptr, C_ptr,
                  M, K,
                  BLOCK_K: tl.constexpr):
    """
    C[m] = sum_k A[m, k] * B[k]
    Each program handles one row m of A.
    A: (M, K) row-major
    B: (K, 1)
    C: (M, 1)
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Loop over rows with strided access
    for m in range(pid, M, nprog):
        acc = 0.0
        a_base = A_ptr + m * K
        for k_start in range(0, K, BLOCK_K):
            k_offsets = k_start + tl.arange(0, BLOCK_K)
            a_mask = k_offsets < K
            a = tl.load(a_base + k_offsets, mask=a_mask, other=0.0)
            b = tl.load(B_ptr + k_offsets, mask=a_mask, other=0.0)
            acc += tl.sum(a * b)
        tl.store(C_ptr + m, acc)


class ModelNew(nn.Module):
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        A = A.contiguous()
        B = B.contiguous()
        M, K = A.shape
        C = torch.empty((M, 1), dtype=A.dtype, device=A.device)
        grid = (256,)
        matvec_kernel[grid](A, B, C, M, K, BLOCK_K=1024)
        return C
