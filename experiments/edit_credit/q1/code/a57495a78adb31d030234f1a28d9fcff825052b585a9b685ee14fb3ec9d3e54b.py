import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_linear1_kernel(x_ptr, w1_ptr, b1_ptr, out1_ptr,
                               M, K1, N1,
                               BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K1
    x = tl.load(x_ptr + offs_m[:, None] * K1 + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)
    a = (x > 0).to(tl.float32)
    b = (x < 0.5).to(tl.float32)
    mask_result = tl.minimum(a + b, 1.0)

    offs_n1 = tl.arange(0, BLOCK_K)
    mask_n1 = offs_n1 < N1
    w1 = tl.load(w1_ptr + offs_n1[None, :] * K1 + offs_k[:, None],
                 mask=mask_n1[None, :] & mask_k[:, None], other=0.0)
    out1 = tl.dot(mask_result, w1)
    b1 = tl.load(b1_ptr + offs_n1, mask=mask_n1, other=0.0)
    out1 += b1[None, :]

    tl.store(out1_ptr + offs_m[:, None] * N1 + offs_n1[None, :], out1,
             mask=mask_m[:, None] & mask_n1[None, :])


@triton.jit
def _linear2_kernel(a_ptr, w_ptr, b_ptr, out_ptr,
                    M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                mask=mask_n[None, :] & mask_k[:, None], other=0.0)
    out = tl.dot(a, w)
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    out += bias[None, :]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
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

        out1 = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        BM = 128
        BK = 64
        _logical_or_linear1_kernel[(triton.cdiv(M, BM),)](
            x, w1, b1, out1, M, K1, N1,
            BLOCK_M=BM, BLOCK_K=BK)

        out2 = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BN2 = 16
        _linear2_kernel[(triton.cdiv(M, BM),)](
            out1, w2, b2, out2, M, K2, N2,
            BLOCK_M=BM, BLOCK_K=BK, BLOCK_N=BN2)

        return out2
