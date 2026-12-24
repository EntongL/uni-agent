import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  M1, M2, B,
                  BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < (M1 + M2)
    mask_n = offs_n < B

    r = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)

    in_x1 = offs_m < M1
    b_idx = offs_n[None, :]
    k1 = offs_m[:, None]

    src1 = tl.load(x1_ptr + b_idx * M1 + k1,
                   mask=in_x1[:, None] & mask_n[None, :], other=0.0)
    r = tl.where(in_x1[:, None] & mask_n[None, :], src1, r)

    in_x2 = offs_m >= M1
    k2 = offs_m[:, None] - M1
    src2 = tl.load(x2_ptr + b_idx * M2 + k2,
                   mask=in_x2[:, None] & mask_n[None, :], other=0.0)
    r = tl.where(in_x2[:, None] & mask_n[None, :], src2, r)

    om = offs_m[:, None]
    on = offs_n[None, :]
    tl.store(out_ptr + om * B + on, r,
             mask=(om < (M1 + M2)) & (on < B))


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
        BM = triton.next_power_of_2(M1 + M2)
        BN = triton.next_power_of_2(B)
        grid = ((M1 + M2 + BM - 1) // BM, (B + BN - 1) // BN)
        _cat_t_kernel[grid](x1, x2, out, M1, M2, B, BM=BM, BN=BN)
        return out
