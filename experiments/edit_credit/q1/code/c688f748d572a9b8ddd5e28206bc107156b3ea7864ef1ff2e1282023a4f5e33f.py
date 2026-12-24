import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X_ptr, Y_ptr, O_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    o_b_stride, o_m_stride, o_n_stride,
    M, N, K, dim,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)

    mm = offs_m < M
    kk = offs_k < K
    nn = offs_n < N

    a = tl.load(X_ptr + pid_b * x_batch_stride + offs_m[:, None] * x_m_stride + offs_k[None, :] * x_k_stride,
                mask=mm[:, None] & kk[None, :], other=0.0)          # [BM, BK]
    bmat = tl.load(Y_ptr + pid_b * y_batch_stride + offs_k[:, None] * y_k_stride + offs_n[None, :] * y_n_stride,
                   mask=kk[:, None] & nn[None, :], other=0.0)       # [BK, BN]

    row = tl.sum(a[:, :, None] * bmat[None, :, :], axis=1)          # [BM, BN] full C[m, n] for this b

    if dim == 2:
        # count over N -> per (b, m)
        cnt = tl.sum((row != 0).to(tl.int64), axis=1)               # [BM]
        om = offs_m
        o_off = (pid_b * M + om) * o_m_stride
        m_store = om < M
        tl.store(O_ptr + o_off, cnt, mask=m_store)
    elif dim == 1:
        # count over M -> per (b, n)
        cnt = tl.sum(((row != 0).to(tl.int64) & mm[:, None]), axis=0)  # [BN]
        on = offs_n
        o_off = (pid_b * N + on) * o_n_stride
        n_store = on < N
        tl.store(O_ptr + o_off, cnt, mask=n_store)
    else:
        # count over K -> per (m, n)
        nz = tl.sum((row != 0).to(tl.int64), axis=1)                # [BM] per (m,n)
        o_off = offs_m[:, None] * o_m_stride + offs_n[None, :] * o_n_stride
        tl.store(O_ptr + o_off, nz[:, None], mask=mm[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        dev = x.device
        dim = self.dim

        BM = triton.next_power_of_2(M)
        BK = triton.next_power_of_2(K)
        BN = triton.next_power_of_2(N)

        if dim == 2:
            out_shape = (B, M)
            o_bs, o_ms, o_ns = B * M, M, 1
        elif dim == 1:
            out_shape = (B, N)
            o_bs, o_ms, o_ns = B * N, N, 1
        else:
            out_shape = (M, N)
            o_bs, o_ms, o_ns = M * N, N, 1

        out = torch.empty(out_shape, device=dev, dtype=torch.int64)
        grid = ((M + BM - 1) // BM, B)
        _fused_kernel[grid](
            x, y, out,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            o_bs, o_ms, o_ns,
            M, N, K, dim,
            BM=BM, BK=BK, BN=BN,
        )
        return out
