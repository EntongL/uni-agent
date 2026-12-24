import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference Model: out = F.normalize(torch.transpose(x, 0, 1), p=1.0, dim=0)
#   x has shape (M, K, C).  transpose(x, 0, 1) -> (K, M, C).
#   F.normalize(p=1.0, dim=0) L1-normalizes along axis 0 (the M axis).
#   out[j, i, c] = x[i, j, c] / ( sum_{i'} |x[i', j, c]| + eps ),  eps = 1e-12
# i.e. each column (fixed j, c) over i is divided by its L1 norm.
@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, M, K, C, eps,
                                BM: tl.constexpr, BC: tl.constexpr):
    j = tl.program_id(0)
    ib = tl.program_id(1)
    cb = tl.program_id(2)

    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    m_mask = offs_m < M
    c_mask = offs_c < C
    full = m_mask[:, None] & c_mask[None, :]

    # x[i, j, c] lives at x_ptr + (i*K + j)*C + c.  Load a contiguous i-block
    # for this (j, c-block): shape (BM, BC), rows = i, cols = c.
    src = x_ptr + (ib * BM + offs_m)[:, None] * (K * C) + j * C + (cb * BC + offs_c)[None, :]
    xv = tl.load(src, mask=full, other=0.0)
    xvf = xv.to(tl.float32)

    # Column L1 norm over i for each c: sum_i |x[i, j, c]|.  shape (BC,)
    colsum = tl.sum(tl.abs(xvf), 0)
    norm = colsum + eps                                  # F.normalize default eps=1e-12

    # out[j, i, c] lives at out_ptr + (j*M + i)*C + c.
    dst = out_ptr + (j * M + (ib * BM + offs_m)[:, None]) * C + (cb * BC + offs_c)[None, :]
    tl.store(dst, xvf / norm[None, :], mask=full)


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
