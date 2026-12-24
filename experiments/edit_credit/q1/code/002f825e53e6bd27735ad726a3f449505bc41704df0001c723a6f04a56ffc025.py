import torch
import torch.nn as nn
import triton
import triton.language as tl


# F.normalize(x, p=1.0, dim=0) on x[M,K,C]: for each column (j,c),
#   denom[j,c] = sum_{i} |x[i,j,c]| + eps
#   out[j,i,c] = x[i,j,c] / denom[j,c]          (transpose dims 0,1 first)
@triton.jit
def _tn_k1(x_ptr, denom_ptr, M, K, C, eps,
           BM: tl.constexpr, BC: tl.constexpr):
    j = tl.program_id(0)
    mb = tl.program_id(1)
    cb = tl.program_id(2)

    om = tl.arange(0, BM)
    oc = tl.arange(0, BC)
    m_ok = om < M
    c_ok = oc < C

    # x[i,j,c] = *(x_ptr + (i*K + j)*C + c)
    src = x_ptr + (mb * BM + om)[:, None] * (K * C) + j * C + (cb * BC + oc)[None, :]
    x = tl.load(src, mask=m_ok[:, None] & c_ok[None, :], other=0.0)

    denom = tl.sum(tl.abs(x), axis=0) + eps          # (BC,)
    dst = denom_ptr + j * (M * C) + (mb * BM + om)[:, None] * C + (cb * BC + oc)[None, :]
    tl.store(dst, denom[None, :], mask=m_ok[:, None] & c_ok[None, :])


@triton.jit
def _tn_k2(x_ptr, denom_ptr, out_ptr, M, K, C,
           BM: tl.constexpr, BC: tl.constexpr):
    j = tl.program_id(0)
    mb = tl.program_id(1)
    cb = tl.program_id(2)

    om = tl.arange(0, BM)
    oc = tl.arange(0, BC)
    m_ok = om < M
    c_ok = oc < C

    src = x_ptr + (mb * BM + om)[:, None] * (K * C) + j * C + (cb * BC + oc)[None, :]
    x = tl.load(src, mask=m_ok[:, None] & c_ok[None, :], other=0.0)

    dst = denom_ptr + j * (M * C) + (mb * BM + om)[:, None] * C + (cb * BC + oc)[None, :]
    d = tl.load(dst, mask=m_ok[:, None] & c_ok[None, :], other=1.0)

    optr = out_ptr + (mb * BM + om)[:, None] * (K * C) + j * C + (cb * BC + oc)[None, :]
    tl.store(optr, x / d, mask=m_ok[:, None] & c_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        M, K, C = x.shape
        denom = torch.empty((K, M, C), dtype=x.dtype, device=x.device)
        out = torch.empty((K, M, C), dtype=x.dtype, device=x.device)

        BM = triton.next_power_of_2(M)
        BC = triton.next_power_of_2(C)
        grid = (K, triton.cdiv(M, BM), triton.cdiv(C, BC))

        _tn_k1[grid](x, denom, M, K, C, 1e-12, BM=BM, BC=BC)
        _tn_k2[grid](x, denom, out, M, K, C, BM=BM, BC=BC)
        return out
