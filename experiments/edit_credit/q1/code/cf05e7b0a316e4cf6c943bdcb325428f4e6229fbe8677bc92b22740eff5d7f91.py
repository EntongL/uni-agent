import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_addmm_kernel(
    Xp, Wp, Bp, Op,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=Xp.dtype.element_ty)

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = Wp + offs_k[:, None] * N + offs_n[None, :]

    for _ in range(0, K, BLOCK_K):
        k_mask = offs_k < K
        x_mask = mask_m[:, None] & k_mask[None, :]
        w_mask = k_mask[:, None] & mask_n[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        xe = tl.exp(x)
        acc += tl.dot(xe, w)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    # add bias
    b_mask = mask_n
    b = tl.load(Bp + offs_n, mask=b_mask, other=0.0)
    acc += b[None, :]

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    o_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(o_ptrs, acc, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, weight_shape, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = x.shape[1]
        N = self.weight.shape[1]
        weight = self.weight.contiguous()
        bias = self.bias.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = min(triton.next_power_of_2(N), 32)
        BLOCK_K = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _exp_addmm_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
