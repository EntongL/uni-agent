import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for m0 in range(0, M, BM):
        m_offs = m0 + tl.arange(0, BM)
        m_mask = m_offs < M
        ptr = x_ptr + m_offs[:, None] * N + n_offs[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        tile = tl.load(ptr, mask=mask, other=0.0)
        acc += tl.sum(tile, axis=0)
    tl.store(out_ptr + n_offs, acc, mask=n_mask)


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    m_offs = pid_m * BM + tl.arange(0, BM)
    m_mask = m_offs < M
    acc = tl.zeros((BM,), dtype=x_ptr.dtype.element_ty)
    for n0 in range(0, N, BN):
        n_offs = n0 + tl.arange(0, BN)
        n_mask = n_offs < N
        ptr = x_ptr + m_offs[:, None] * N + n_offs[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        tile = tl.load(ptr, mask=mask, other=0.0)
        acc += tl.sum(tile, axis=1)
    tl.store(out_ptr + m_offs, acc, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        if self.dim == 0:
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            BM = min(32, triton.next_power_of_2(M))
            BN = min(64, triton.next_power_of_2(N))
            grid = (triton.cdiv(N, BN),)
            _sum_dim0_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        else:
            out = torch.empty(M, dtype=x.dtype, device=x.device)
            BM = min(32, triton.next_power_of_2(M))
            BN = min(64, triton.next_power_of_2(N))
            grid = (triton.cdiv(M, BM),)
            _sum_dim1_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
