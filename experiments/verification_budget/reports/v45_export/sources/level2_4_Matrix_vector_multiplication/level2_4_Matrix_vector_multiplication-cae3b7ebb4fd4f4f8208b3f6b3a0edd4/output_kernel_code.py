import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mv_kernel(A_ptr, B_ptr, out_ptr, K, BLOCK_K: tl.constexpr):
    # One program computes one output row: out[m] = sum_k A[m, k] * B[k]
    m = tl.program_id(0)

    a_base = A_ptr + m * K
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs = k + tl.arange(0, BLOCK_K)
        a = tl.load(a_base + offs).to(tl.float32)
        b = tl.load(B_ptr + offs).to(tl.float32)
        acc += a * b
    result = tl.sum(acc, axis=0)
    tl.store(out_ptr + m, result)


class ModelNew(nn.Module):
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        A = A.contiguous()
        B = B.contiguous()
        M = A.shape[0]
        K = A.shape[1]

        out = torch.empty((M, 1), dtype=A.dtype, device=A.device)

        BLOCK_K = 1024
        # Each program handles one row of A (one output element).
        grid = (M,)
        _mv_kernel[grid](A, B, out, K, BLOCK_K=BLOCK_K)
        return out
