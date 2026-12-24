import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.logical_or(x > 0, x < 0.5).to(tl.float32)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _linear_kernel(a_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # weight is [N, K]; load w[n, k]
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, w)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, module_dict_size, num_classes):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {
                "module1": nn.Linear(module_dict_size, module_dict_size),
                "module2": nn.Linear(module_dict_size, num_classes),
            }
        )

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        mask_result = torch.empty_like(x)
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _logical_or_kernel[grid](x, mask_result, n_elements, BLOCK=BLOCK)

        # module1: [M, K] x [K, N]
        M = x.shape[0]
        K1 = self.module_dict["module1"].weight.shape[1]
        N1 = self.module_dict["module1"].weight.shape[0]
        w1 = self.module_dict["module1"].weight  # [N1, K1]
        b1 = self.module_dict["module1"].bias
        out1 = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 32, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_kernel[grid1](mask_result, w1, b1, out1, M, N1, K1,
                              BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        # module2: [M, K2] x [K2, N2]
        K2 = self.module_dict["module2"].weight.shape[1]
        N2 = self.module_dict["module2"].weight.shape[0]
        w2 = self.module_dict["module2"].weight  # [N2, K2]
        b2 = self.module_dict["module2"].bias
        out2 = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _linear_kernel[grid2](out1, w2, b2, out2, M, N2, K2,
                              BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        return out2
