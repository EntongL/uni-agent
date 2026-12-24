import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(
    x_ptr, other_ptr, w_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OTHER_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # isin: for each x element, is it in other?
        hit = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int32)
        for o in range(0, OTHER_N):
            ov = tl.load(other_ptr + o)
            hit += (x == ov).to(tl.int32)
        mask_k = offs_k < K
        x_masked = tl.where(mask_k[None, :], x, 0.0)
        contrib = tl.where(hit > 0, 1.0, 0.0) * tl.where(mask_k[None, :], 1.0, 0.0)
        w = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_k[:, None], other=0.0)
        acc += contrib[:, None] * w

    out = acc
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.matmul_weight.shape[1]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            OTHER_N=self.other.numel(),
        )
        return out
