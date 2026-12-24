import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, K1, N1, K2, N2,
                  BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N2: tl.constexpr):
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

    # linear1: out1[m, n1] = sum_k(mask_result[m, k] * w1[n1, k]) + b1[n1]
    # w1 is [N1, K1], load as [N1, K1]
    offs_n1 = tl.arange(0, BLOCK_K)
    mask_n1 = offs_n1 < N1
    w1 = tl.load(w1_ptr + offs_n1[:, None] * K1 + offs_k[None, :],
                 mask=mask_n1[:, None] & mask_k[None, :], other=0.0)
    # out1[m, n1] = sum_k(mask_result[m, k] * w1[n1, k])
    # mask_result is [BLOCK_M, BLOCK_K], w1 is [BLOCK_K, BLOCK_K] (n1, k)
    # Need: sum over k of mask_result[m, k] * w1[n1, k]
    # = mask_result @ w1^T, but do it element-wise
    out1 = tl.sum(mask_result[:, :, None] * w1[None, :, :], axis=1)  # [BLOCK_M, BLOCK_K]
    b1 = tl.load(b1_ptr + offs_n1, mask=mask_n1, other=0.0)
    out1 += b1[None, :]

    # linear2: out2[m, n2] = sum_k(out1[m, k] * w2[n2, k]) + b2[n2]
    offs_n2 = tl.arange(0, BLOCK_N2)
    mask_n2 = offs_n2 < N2
    w2 = tl.load(w2_ptr + offs_n2[:, None] * K2 + offs_k[None, :],
                 mask=mask_n2[:, None] & mask_k[None, :], other=0.0)
    out2 = tl.sum(out1[:, :, None] * w2[None, :, :], axis=1)  # [BLOCK_M, BLOCK_N2]
    b2 = tl.load(b2_ptr + offs_n2, mask=mask_n2, other=0.0)
    out2 += b2[None, :]

    tl.store(out_ptr + offs_m[:, None] * N2 + offs_n2[None, :], out2,
             mask=mask_m[:, None] & mask_n2[None, :])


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
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BM = 32
        BK = 64
        BN2 = 16
        grid = (triton.cdiv(M, BM),)
        _fused_kernel[grid](x, w1, b1, w2, b2, out,
                            M, K1, N1, K2, N2,
                            BLOCK_M=BM, BLOCK_K=BK, BLOCK_N2=BN2)
        return out
