import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     N, D,
                     BM: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = pid_d * BD + tl.arange(0, BD)
    offs_k = tl.arange(0, 3)

    m_mask = offs_m < N
    d_mask = offs_d < D

    # x shape (N, 3, D): index = m*3*D + k*D + d
    x_ptrs = x_ptr + offs_m[:, None, None] * (3 * D) + offs_k[None, :, None] * D + offs_d[None, None, :]
    xmask = m_mask[:, None, None] & d_mask[None, None, :]
    xv = tl.load(x_ptrs, mask=xmask, other=1.0)

    # product over k
    p = tl.sum(xv, axis=1)  # (BM, BD)

    # other shape (1, D): index = d
    other_ptrs = other_ptr + offs_d
    o = tl.load(other_ptrs, mask=d_mask, other=0)

    # float -> int64 -> xor -> float32
    pi = p.to(tl.int64)
    oi = o.to(tl.int64)
    xored = pi ^ oi

    out_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    omask = m_mask[:, None] & d_mask[None, :]
    tl.store(out_ptrs, xored.to(tl.float32), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N = x.shape[0]
        D = x.shape[2]
        out = torch.empty((N, 1, D, D), dtype=torch.float32, device=x.device)
        BM = 8
        BD = 64
        grid = (triton.cdiv(N, BM), triton.cdiv(D, BD))
        _prod_xor_kernel[grid](x, self.other, out, N, D, BM=BM, BD=BD)
        return out
