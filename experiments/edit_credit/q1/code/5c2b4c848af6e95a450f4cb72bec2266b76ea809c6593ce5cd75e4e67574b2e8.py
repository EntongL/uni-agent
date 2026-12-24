import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_2d(
    x_ptr, out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
    REDUCE_DIM: tl.constexpr,
):
    # x shape [M, N]; out shape [N] if REDUCE_DIM==0 else [M]
    if REDUCE_DIM == 0:
        pid_n = tl.program_id(0)
        n_offs = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
        for m0 in range(0, M, BM):
            m_offs = m0 + tl.arange(0, BM)
            m_mask = m_offs < M
            n_mask = n_offs < N
            ptr = x_ptr + m_offs[:, None] * N + n_offs[None, :]
            mask = m_mask[:, None] & n_mask[None, :]
            tile = tl.load(ptr, mask=mask, other=0.0)
            acc += tl.sum(tile, axis=0)
        out_offs = pid_n * BN + tl.arange(0, BN)
        omask = out_offs < N
        tl.store(out_ptr + out_offs, acc, mask=omask)
    else:
        pid_m = tl.program_id(0)
        m_offs = pid_m * BM + tl.arange(0, BM)
        acc = tl.zeros((BM,), dtype=x_ptr.dtype.element_ty)
        for n0 in range(0, N, BN):
            n_offs = n0 + tl.arange(0, BN)
            m_mask = m_offs < M
            n_mask = n_offs < N
            ptr = x_ptr + m_offs[:, None] * N + n_offs[None, :]
            mask = m_mask[:, None] & n_mask[None, :]
            tile = tl.load(ptr, mask=mask, other=0.0)
            acc += tl.sum(tile, axis=1)
        out_offs = pid_m * BM + tl.arange(0, BM)
        omask = out_offs < M
        tl.store(out_ptr + out_offs, acc, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() != 2:
            x2 = x.reshape(-1, x.shape[-1])
            flat_out = torch.empty(x2.shape[1], dtype=x.dtype, device=x.device)
            M = x2.shape[0]
            N = x2.shape[1]
            BM = min(64, triton.next_power_of_2(M))
            BN = min(64, triton.next_power_of_2(N))
            if self.dim == 0:
                _sum_reduce_2d[(N // BN,)](x2, flat_out, M, N, BM=BM, BN=BN, REDUCE_DIM=0)
            else:
                _sum_reduce_2d[(M // BM,)](x2, flat_out, M, N, BM=BM, BN=BN, REDUCE_DIM=1)
            # dim 1 of a 2D flatten == original last dim; result [N]
            return flat_out.reshape(x.shape[:x.dim() - 1])
        M, N = x.shape
        if self.dim == 0:
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            BM = min(64, triton.next_power_of_2(M))
            BN = min(64, triton.next_power_of_2(N))
            _sum_reduce_2d[(N // BN,)](x, out, M, N, BM=BM, BN=BN, REDUCE_DIM=0)
        else:
            out = torch.empty(M, dtype=x.dtype, device=x.device)
            BM = min(64, triton.next_power_of_2(M))
            BN = min(64, triton.next_power_of_2(N))
            _sum_reduce_2d[(M // BM,)](x, out, M, N, BM=BM, BN=BN, REDUCE_DIM=1)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
