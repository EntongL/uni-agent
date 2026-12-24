import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, K1, N1, K2, N2,
                  BLOCK_M: tl.constexpr, BLOCK_N1: tl.constexpr, BLOCK_N2: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # --- logical_or: mask_result[m, k] = (x[m,k] > 0) | (x[m,k] < 0.5) ---
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K1
    x = tl.load(x_ptr + offs_m[:, None] * K1 + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)
    a = (x > 0).to(tl.float32)
    b = (x < 0.5).to(tl.float32)
    mask_result = tl.minimum(a + b, 1.0)

    # --- linear1: out1 = mask_result @ w1^T + b1 ---
    offs_n1 = tl.arange(0, BLOCK_N1)
    mask_n1 = offs_n1 < N1
    w1 = tl.load(w1_ptr + offs_n1[None, :] * K1 + offs_k[:, None],
                 mask=mask_n1[None, :] & mask_k[:, None], other=0.0)
    out1 = tl.dot(mask_result, w1)
    b1 = tl.load(b1_ptr + offs_n1, mask=mask_n1, other=0.0)
    out1 += b1[None, :]

    # --- linear2: out2 = out1 @ w2^T + b2 ---
    offs_n2 = tl.arange(0, BLOCK_N2)
    mask_n2 = offs_n2 < N2
    w2 = tl.load(w2_ptr + offs_n2[None, :] * K2 + offs_k[:, None],
                 mask=mask_n2[None, :] & mask_k[:, None], other=0.0)
    out2 = tl.dot(out1, w2)
    b2 = tl.load(b2_ptr + offs_n2, mask=mask_n2, other=0.0)
    out2 += b2[None, :]

    # Store only the slice for this pid_n
    store_n2 = pid_n * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    tl.store(out_ptr + offs_m[:, None] * N2 + store_n2[None, :], out2,
             mask=mask_m[:, None] & (store_n2[None, :] < N2))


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
        BN1 = 64
        BN2 = 16
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_kernel[grid](x, w1, b1, w2, b2, out,
                            M, K1, N1, K2, N2,
                            BLOCK_M=BM, BLOCK_N1=BN1, BLOCK_N2=BN2, BLOCK_K=BK)
        return out
