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
def _dual_linear_kernel(a_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                        M, K1, N1, K2, N2,
                        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N2: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K1
    a = tl.load(a_ptr + offs_m[:, None] * K1 + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)

    offs_n1 = tl.arange(0, BLOCK_K)
    mask_n1 = offs_n1 < N1
    w1 = tl.load(w1_ptr + offs_n1[None, :] * K1 + offs_k[:, None],
                 mask=mask_n1[None, :] & mask_k[:, None], other=0.0)
    out1 = tl.dot(a, w1)
    b1 = tl.load(b1_ptr + offs_n1, mask=mask_n1, other=0.0)
    out1 += b1[None, :]

    offs_n2 = tl.arange(0, BLOCK_N2)
    mask_n2 = offs_n2 < N2
    w2 = tl.load(w2_ptr + offs_n2[None, :] * K2 + offs_k[:, None],
                 mask=mask_n2[None, :] & mask_k[:, None], other=0.0)
    out2 = tl.dot(out1, w2)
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

        mask_out = torch.empty_like(x)
        N = x.numel()
        BLOCK_E = 256
        _logical_or_kernel[(triton.cdiv(N, BLOCK_E),)](x, mask_out, N, BLOCK=BLOCK_E)

        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)
        BM = 128
        BK = 64
        BN2 = 16
        _dual_linear_kernel[(triton.cdiv(M, BM),)](
            mask_out, w1, b1, w2, b2, out,
            M, K1, N1, K2, N2,
            BLOCK_M=BM, BLOCK_K=BK, BLOCK_N2=BN2)

        return out
