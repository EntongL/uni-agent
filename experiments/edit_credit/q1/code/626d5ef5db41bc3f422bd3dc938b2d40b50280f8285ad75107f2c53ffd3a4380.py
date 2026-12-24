import torch
import triton
import triton.language as tl


@triton.jit
def _sum_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr, REDUCE_DIM: tl.constexpr):
    if REDUCE_DIM == 0:
        pid = tl.program_id(0)
        offs = pid * BN + tl.arange(0, BN)
        mask = offs < N
        acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
        for m0 in range(0, M, BM):
            m_offs = m0 + tl.arange(0, BM)
            mmask = m_offs < M
            ptr = x_ptr + m_offs[:, None] * N + offs[None, :]
            tile = tl.load(ptr, mask=mmask[:, None] & mask[None, :], other=0.0)
            acc += tl.sum(tile, axis=0)
        tl.store(out_ptr + offs, acc, mask=mask)
    else:
        pid = tl.program_id(0)
        offs = pid * BM + tl.arange(0, BM)
        mask = offs < M
        acc = tl.zeros((BM,), dtype=x_ptr.dtype.element_ty)
        for n0 in range(0, N, BN):
            n_offs = n0 + tl.arange(0, BN)
            nmask = n_offs < N
            ptr = x_ptr + offs[:, None] * N + n_offs[None, :]
            tile = tl.load(ptr, mask=mask[:, None] & nmask[None, :], other=0.0)
            acc += tl.sum(tile, axis=1)
        tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        if self.dim == 0:
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            BM = 32
            BN = 64
            grid = (triton.cdiv(N, BN),)
        else:
            out = torch.empty(M, dtype=x.dtype, device=x.device)
            BM = 32
            BN = 64
            grid = (triton.cdiv(M, BM),)
        _sum_kernel[grid](x, out, M, N, BM=BM, BN=BN, REDUCE_DIM=self.dim)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
