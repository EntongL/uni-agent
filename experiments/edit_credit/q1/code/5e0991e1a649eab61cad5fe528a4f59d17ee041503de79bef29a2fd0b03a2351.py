import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  B, dim1, dim2, D,
                  K1, K2, K3, K4, K5, K6,
                  x1_e1, x2_e1,
                  BM, BN):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)

    in1 = (m[:, None] < dim1) & (n[None, :] < B)
    in2 = (m[:, None] >= dim1) & (m[:, None] < D) & (n[None, :] < B)

    # out[m, n] = (m < dim1) ? x1[n, m] : x2[n, m - dim1]
    x1m = n[None, :] * K1 + m[:, None] * K2
    x1v = tl.load(x1_ptr + tl.where(in1, x1m, 0), mask=in1, other=0.0)

    m2 = m - dim1
    x2m = n[None, :] * K3 + m2[:, None] * K4
    x2v = tl.load(x2_ptr + tl.where(in2, x2m, 0), mask=in2, other=0.0)

    val = tl.where(m[:, None] < dim1, x1v, x2v)

    o = m[:, None] * K5 + n[None, :] * K6
    omask = (m[:, None] < D) & (n[None, :] < B)
    tl.store(out_ptr + o, val, mask=omask)


def _npow2(x):
    r = 1
    while r < x:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        if self.cat_dim == 0:
            B = x1.shape[1]
            dim1 = self.dim1
            dim2 = self.dim2
            D = dim1 + dim2
            out = torch.empty((D, B), device=x1.device, dtype=x1.dtype)
            K1 = x1.stride(0)
            K2 = x1.stride(1)
            K3 = x2.stride(0)
            K4 = x2.stride(1)
            K5 = out.stride(0)
            K6 = out.stride(1)
            BM = max(16, _npow2(D))
            BN = max(16, _npow2(B))
            grid = (triton.cdiv(D, BM), triton.cdiv(B, BN))
            _cat_t_kernel[grid](x1, x2, out, B, dim1, dim2, D,
                                K1, K2, K3, K4, K5, K6,
                                x1.numel(), x2.numel(), BM, BN)
            return out

        B = x1.shape[0]
        dim1 = self.dim1
        dim2 = self.dim2
        D = dim1 + dim2
        out = torch.empty((D, B), device=x1.device, dtype=x1.dtype)

        K1 = x1.stride(0)
        K2 = x1.stride(1)
        K3 = x2.stride(0)
        K4 = x2.stride(1)
        K5 = out.stride(0)
        K6 = out.stride(1)

        BM = max(16, _npow2(D))
        BN = max(16, _npow2(B))

        grid = (triton.cdiv(D, BM), triton.cdiv(B, BN))
        _cat_t_kernel[grid](x1, x2, out, B, dim1, dim2, D,
                            K1, K2, K3, K4, K5, K6,
                            x1.numel(), x2.numel(), BM, BN)
        return out
