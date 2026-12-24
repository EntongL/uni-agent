import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.minimum((x > 0).to(tl.float32) + (x < 0.5).to(tl.float32), 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _linear_kernel(a_ptr, w_ptr, b_ptr, out_ptr,
                   M, K, N,
                   BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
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
        # w is [N, K], load w[n, k] -> transpose to [K, N]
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
        M = x.shape[0]
        K1 = self.module_dict["module1"].weight.shape[1]
        N1 = self.module_dict["module1"].weight.shape[0]
        K2 = self.module_dict["module2"].weight.shape[1]
        N2 = self.module_dict["module2"].weight.shape[0]
        w1 = self.module_dict["module1"].weight
        b1 = self.module_dict["module1"].bias
        w2 = self.module_dict["module2"].weight
        b2 = self.module_dict["module2"].bias

        # Step 1: logical_or
        mask_out = torch.empty_like(x)
        N = x.numel()
        BLOCK_E = 256
        _logical_or_kernel[(triton.cdiv(N, BLOCK_E),)](x, mask_out, N, BLOCK=BLOCK_E)

        # Step 2: linear1
        out1 = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        BM, BK, BN = 32, 64, 64
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
            mask_out, w1, b1, out1, M, K1, N1,
            BLOCK_M=BM, BLOCK_K=BK, BLOCK_N=BN)

        # Step 3: linear2
        out2 = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BN2 = 16
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN2))](
            out1, w2, b2, out2, M, K2, N2,
            BLOCK_M=BM, BLOCK_K=BK, BLOCK_N=BN2)

        return out2
