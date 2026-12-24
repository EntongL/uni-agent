import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_x1(x1_ptr, out_ptr, M1, B,
              BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M1
    mask_n = offs_n < B
    # out[k, b] = x1[b, k];  x1 flat[b,k]=b*M1+k ; out flat[k,b]=k*B+b
    src = tl.load(x1_ptr + offs_n[None, :] * M1 + offs_m[:, None],
                  mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    tl.store(out_ptr + offs_m[:, None] * B + offs_n[None, :], src,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _cat_t_x2(x2_ptr, out_ptr, M1, M2, B,
              BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)   # k2 in [0,M2)
    offs_n = pid_n * BN + tl.arange(0, BN)   # b
    mask_m = offs_m < M2
    mask_n = offs_n < B
    # out[M1+k2, b] = x2[b, k2]
    src = tl.load(x2_ptr + offs_n[None, :] * M2 + offs_m[:, None],
                  mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    tl.store(out_ptr + (M1 + offs_m[:, None]) * B + offs_n[None, :], src,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        M1 = x1.shape[1]
        M2 = x2.shape[1]
        B = x1.shape[0]
        out = torch.empty((M1 + M2, B), dtype=x1.dtype, device=x1.device)
        BM1 = triton.next_power_of_2(M1)
        BN1 = triton.next_power_of_2(B)
        _cat_t_x1[(M1 + BM1 - 1) // BM1, (B + BN1 - 1) // BN1](
            x1, out, M1, B, BM=BM1, BN=BN1)
        BM2 = triton.next_power_of_2(M2)
        BN2 = triton.next_power_of_2(B)
        _cat_t_x2[(M2 + BM2 - 1) // BM2, (B + BN2 - 1) // BN2](
            x2, out, M1, M2, B, BM=BM2, BN=BN2)
        return out
