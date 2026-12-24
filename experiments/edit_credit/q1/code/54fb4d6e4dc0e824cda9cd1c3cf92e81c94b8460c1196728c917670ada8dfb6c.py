import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       R, C, D,
                       N, M, K,
                       stride_xr, stride_xc, stride_xd,
                       stride_ir, stride_ic, stride_id,
                       stride_or, stride_oc, stride_od,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * M * K
    r = offs // (M * K)
    c = (offs // K) % M
    d = offs % K

    base = r * stride_ir + c * stride_ic + d * stride_id
    j = tl.load(IDX + base, mask=mask, other=0)
    src = r * stride_xr + j * stride_xc + d * stride_xd
    x = tl.load(X + src, mask=mask, other=0.0)
    x = x * 2.0
    obase = r * stride_or + c * stride_oc + d * stride_od
    tl.store(OUT + obase, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices, dtype=x.dtype)
        x = x.contiguous()
        indices = indices.contiguous()
        out = out.contiguous()

        N, M, K = indices.shape
        R, C, D = x.shape

        def grid(meta):
            return (triton.cdiv(N * M * K, meta['BLOCK_SIZE']),)

        _mul_gather_kernel[grid](
            x, indices, out,
            R, C, D,
            N, M, K,
            x.stride(0), x.stride(1), x.stride(2),
            indices.stride(0), indices.stride(1), indices.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_SIZE=128,
        )
        return out
