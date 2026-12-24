import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(X, IDX, SRC, OUT,
                             C, K,
                             BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    x_ptrs = X + pid_b * C + offs_c
    x = tl.load(x_ptrs, mask=mask_c, other=0.0)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    # scatter along dim=1: for each class k, OUT[b, idx[b,k]] = src[b,k];
    # later k overwrites earlier k (torch.scatter semantics).
    # Scalar loop over the (small) number of classes; each iteration does a
    # vectorized tl.where over the whole row.
    for k in tl.range(0, K):
        idx_k = tl.load(IDX + pid_b * K + k)
        s_k = tl.load(SRC + pid_b * K + k)
        sp = tl.where(offs_c == idx_k, s_k, sp)

    out_ptrs = OUT + pid_b * C + offs_c
    tl.store(out_ptrs, sp, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        B, C = x.shape
        out = torch.empty_like(x)
        K = self.num_classes
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B,)
        _softplus_scatter_kernel[grid](x, indices, src, out, C, K,
                                       BLOCK_C=BLOCK_C)
        return out
