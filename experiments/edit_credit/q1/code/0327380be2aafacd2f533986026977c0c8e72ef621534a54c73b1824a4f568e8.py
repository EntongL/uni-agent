import torch
import triton
import triton.language as tl


@triton.jit
def _mm_ge_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_k[:, None] * N) + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        k_rem = K - _k * BK
        k_mask = offs_k < k_rem
        a = tl.load(x_ptrs, mask=(mask_m[:, None]) & (k_mask[None, :]), other=0.0)
        b = tl.load(w_ptrs, mask=(k_mask[:, None]) & (mask_n[None, :]), other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    cmp = acc >= bias[None, :]
    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, cmp, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.Tensor(input_dim, hidden_dim))
        self.bias = torch.nn.Parameter(torch.Tensor(hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.normal_(self.weight, 0, 1)
        torch.nn.init.zeros_(self.bias)

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        bias = self.bias.contiguous()
        M, K = x.shape
        N = w.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BM = min(triton.next_power_of_2(M), 64)
        BN = 64
        BK = 64
        if M < BM:
            BM = max(triton.next_power_of_2(M), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_ge_kernel[grid](x, w, bias, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
