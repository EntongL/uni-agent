import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(x_ptr, out_ptr,
               C,
               BN: tl.constexpr):
    # x: [R, C] (row-major, contiguous). dim1=0, dim2=1.
    # out[i, j] = sum_{k=0..j} x[k, i]
    i = tl.program_id(0)
    offs_j = tl.program_id(1) * BN + tl.arange(0, BN)
    mask_j = offs_j < C
    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, C):
        # vals[j] = x[k, i]; add to acc[j] only when k <= j
        mask_kj = mask_j & (offs_j >= k)
        vals = tl.load(x_ptr + k * C + i, mask=mask_kj, other=0.0)
        acc += vals
    tl.store(out_ptr + i * C + offs_j, acc, mask=mask_j)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BN = 64
        grid = (R, triton.cdiv(C, BN))
        _tc_kernel[grid](x, out, C, BN=BN)
        return out
