import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matvec_kernel(
    a_ptr, b_ptr, out_ptr,
    M, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 1D grid: pid covers M rows. Each program computes one output row.
    pid = tl.program_id(0)
    if pid >= M:
        return
    offs_m = pid
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(a_ptr + offs_m * K + offs_k, mask=mask_k, other=0.0)
        b = tl.load(b_ptr + offs_k, mask=mask_k, other=0.0)
        acc += a * b
    out = tl.sum(acc, axis=0)
    tl.store(out_ptr + offs_m, out)


class ModelNew(nn.Module):
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        A = A.contiguous()
        B = B.contiguous()
        M, K = A.shape
        out = torch.empty((M, 1), dtype=A.dtype, device=A.device)
        BLOCK_K = 1024
        BLOCK_M = 1
        grid = (M,)
        _matvec_kernel[grid](A, B, out, M, K, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
