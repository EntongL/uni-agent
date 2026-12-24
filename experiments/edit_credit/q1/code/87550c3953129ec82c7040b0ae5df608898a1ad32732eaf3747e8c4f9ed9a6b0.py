import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (Model.forward):
#   x = torch.transpose(x, 0, 1)          # (M, K, C) -> (K, M, C)
#   x = F.normalize(x, p=1.0, dim=0)      # L1-normalize along the (new) dim0 == M axis
#
# Elementwise:  out[j, i, c] = x[i, j, c] / ( sum_{i'} |x[i', j, c]| + eps )
# i.e. for every (j, c) column over i, divide each x[i, j, c] by that column's L1 norm.
# eps = 1e-12 is the default of torch.nn.functional.normalize and is inoperative here
# (the summed L1 norms are O(1) and never near zero), so it only guards the divide.
@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, M, K, C, eps,
                                BM: tl.constexpr, BC: tl.constexpr):
    j = tl.program_id(0)          # fix the (transposed) row index j
    ib = tl.program_id(1)         # block over the i (M) axis
    cb = tl.program_id(2)         # block over the c (C) axis

    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    m_mask = offs_m < M
    c_mask = offs_c < C
    full = m_mask[:, None] & c_mask[None, :]

    # Load a contiguous i-block of the (j, c-block) column: shape (BM, BC), rows=i, cols=c.
    # x[i, j, c] address = (i * K + j) * C + c.
    src = x_ptr + (ib * BM + offs_m)[:, None] * (K * C) + j * C + (cb * BC + offs_c)[None, :]
    xv = tl.load(src, mask=full, other=0.0).to(tl.float32)

    # Column L1 norm over i for each c in this block:  (BC,)
    colsum = tl.sum(tl.abs(xv), 0)
    norm = colsum + eps

    # out[j, i, c] address = (j * M + i) * C + c.  Store the normalized values.
    dst = out_ptr + (j * M + (ib * BM + offs_m)[:, None]) * C + (cb * BC + offs_c)[None, :]
    tl.store(dst, xv / norm[None, :], mask=full)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        M, K, C = x.shape
        out = torch.empty((K, M, C), dtype=x.dtype, device=x.device)
        BM = triton.next_power_of_2(M)
        BC = triton.next_power_of_2(C)
        grid = (K, triton.cdiv(M, BM), triton.cdiv(C, BC))
        _transpose_normalize_kernel[grid](x, out, M, K, C, 1e-12, BM=BM, BC=BC)
        return out
