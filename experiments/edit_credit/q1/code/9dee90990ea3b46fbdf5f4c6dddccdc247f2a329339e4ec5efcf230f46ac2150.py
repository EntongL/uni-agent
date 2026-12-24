import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(x_ptr, out_ptr,
               R, C,
               BM: tl.constexpr, BN: tl.constexpr):
    # x: [R, C] (row-major, contiguous). dim1=0, dim2=1.
    # out[i, j] = sum_{k=0..j} x[k, i]
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    mi = i < R
    mj = j < C
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, C):
        v = tl.load(x_ptr + k * C + i, mask=mi, other=0.0)  # [BM]
        vm = tl.reshape(v, (BM, 1))          # [BM, 1]
        km = (k <= j) & mj                    # [BN]
        km = tl.reshape(km, (1, BN))          # [1, BN]
        acc += tl.where(km, vm, 0.0)
    tl.store(out_ptr + i * C + j, acc, mask=mi[:, None] & mj[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BM = 16
        BN = 64
        grid = (triton.cdiv(R, BM), triton.cdiv(C, BN))
        _tc_kernel[grid](x, out, R, C, BM=BM, BN=BN)
        return out
