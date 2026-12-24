import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_relu_gemm_kernel(
    X_ptr,      # [B, C] one-hot operand, dtype dt (bf16/fp32), row-major
    W_ptr,      # [E, C] nn.Linear weight, dtype dt, row-major contiguous
    B_ptr,      # [E] nn.Linear bias
    OUT_ptr,    # [B, E] output, dtype dt
    B, C, E,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < B
    mask_n = offs_n < E
    a_ptrs = X_ptr + offs_m[:, None] * C + offs_k[None, :]
    b_ptrs = W_ptr + offs_n[:, None] * C + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, C, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    o_ptrs = OUT_ptr + offs_m[:, None] * E + offs_n[None, :]
    tl.store(o_ptrs, acc.to(OUT_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self._C = classes
        self._E = embedding_dim

    def forward(self, x):
        C = self._C
        E = self._E
        W = self.seq[0].weight          # [E, C] contiguous, dt (bf16 on NPU)
        b = self.seq[0].bias            # [E], dt
        dt = W.dtype
        if x.dim() == 1:
            xh = x
        else:
            xh = x.reshape(-1)
        B = xh.shape[0]
        # exact one-hot operand (torch one-hot == reference's F.one_hot)
        OH = F.one_hot(xh, num_classes=C).to(dt)
        out = torch.empty((B, E), dtype=dt, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(E, BLOCK_N))
        _linear_relu_gemm_kernel[grid](OH, W, b, out, B, C, E,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                       BLOCK_K=BLOCK_K)
        return out
