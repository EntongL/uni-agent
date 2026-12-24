import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_2d(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # 2-D matrix (M, N): out = relu(x) then keep only the lower-triangular
    # block (row >= col).  2-D grid of BM x BN tiles over (M, N).
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    m2 = om[:, None] < M
    n2 = on[None, :] < N
    x = tl.load(x_ptr + om[:, None] * N + on[None, :], mask=m2 & n2, other=0.0)
    x = tl.maximum(x, 0.0)
    x = tl.where(om[:, None] >= on[None, :], x, 0.0)
    tl.store(out_ptr + om[:, None] * N + on[None, :], x, mask=m2 & n2)


@triton.jit
def _relu_tril_4d(x_ptr, out_ptr, HW, W, B: tl.constexpr):
    # 4-D (B_, C, H, W): each (HW x HW) matrix is flattened to HW contiguous
    # elements (H-major).  2-D grid: dim0 = matrix index m in [0, B_*C),
    # dim1 = HW tile t.  Compute relu(x) then keep the lower-triangular block
    # of the square matrix, i.e. flat positions where row >= col.
    m = tl.program_id(0)
    t = tl.program_id(1)
    base = t * B + tl.arange(0, B)
    ok = base < HW
    off = m * HW + base
    x = tl.load(x_ptr + off, mask=ok, other=0.0)
    x = tl.maximum(x, 0.0)
    r = base // W
    c = base % W
    x = tl.where(r >= c, x, 0.0)
    tl.store(out_ptr + off, x, mask=ok)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B_, C_, H_, W_ = x.shape
            HW = H_ * W_
            B = 64
            nt = triton.cdiv(HW, B)
            out = torch.empty_like(x)
            _relu_tril_4d[(B_ * C_, nt)](x, out, HW, W_, B=B)
            return out
        M_, N_ = x.shape
        BM = BN = 64
        out = torch.empty_like(x)
        _relu_tril_2d[(triton.cdiv(M_, BM), triton.cdiv(N_, BN))](
            x, out, M_, N_, BM=BM, BN=BN
        )
        return out
