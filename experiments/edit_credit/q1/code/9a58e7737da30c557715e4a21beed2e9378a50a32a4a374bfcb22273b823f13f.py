import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(
    X_ptr, Y_ptr, C_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    c_batch_stride, c_m_stride, c_n_stride,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mm = offs_m < M
    nn = offs_n < N
    kk = offs_k < K

    a = tl.load(X_ptr + pid_b * x_batch_stride + offs_m[:, None] * x_m_stride + offs_k[None, :] * x_k_stride,
                mask=mm[:, None] & kk[None, :], other=0.0)          # [BM, BK]
    bmat = tl.load(Y_ptr + pid_b * y_batch_stride + offs_k[:, None] * y_k_stride + offs_n[None, :] * y_n_stride,
                   mask=kk[:, None] & nn[None, :], other=0.0)       # [BK, BN]

    acc = tl.sum(a[:, :, None] * bmat[None, :, :], axis=1)          # [BM, BN]

    c_ptrs = C_ptr + pid_b * c_batch_stride + offs_m[:, None] * c_m_stride + offs_n[None, :] * c_n_stride
    tl.store(c_ptrs, acc, mask=mm[:, None] & nn[None, :])


@triton.jit
def _cnz_kernel(
    C_ptr, O_ptr,
    c_b_stride, c_m_stride, c_n_stride,
    eB, eM, eN, R, dim, num_out,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    oi = pid * TILE + tl.arange(0, TILE)
    valid = oi < num_out

    ob = oi // (eM * eN)
    rem = oi % (eM * eN)
    om = rem // eN
    on = rem % eN

    base = tl.where(dim == 0, ob * c_b_stride, tl.zeros_like(om)) \
        + tl.where(dim == 1, om * c_m_stride, tl.zeros_like(om)) \
        + tl.where(dim == 2, on * c_n_stride, tl.zeros_like(om))

    cnt = tl.zeros((TILE,), dtype=tl.int64)
    for r in range(0, R):
        off = tl.where(dim == 0, r * c_b_stride,
                       tl.where(dim == 1, r * c_m_stride, r * c_n_stride))
        vals = tl.load(C_ptr + base + off, mask=valid, other=0.0)
        cnt += (vals != 0).to(tl.int64)

    tl.store(O_ptr + oi, cnt, mask=valid)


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
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        C = torch.empty((B, M, N), device=dev, dtype=x.dtype)
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
        _bmm_kernel[grid](
            x, y, C,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        eB = B if dim != 0 else 1
        eM = M if dim != 1 else 1
        eN = N if dim != 2 else 1
        R = (K, M, N)[dim]
        if dim == 2:
            out_shape = (eB, eM)
        elif dim == 1:
            out_shape = (eB, eN)
        else:
            out_shape = (eM, eN)
        out = torch.empty(out_shape, device=dev, dtype=torch.int64)
        num_out = eB * eM * eN
        TILE = 16
        _cnz_kernel[((num_out + TILE - 1) // TILE,)](
            C, out,
            C.stride(0), C.stride(1), C.stride(2),
            eB, eM, eN, R, dim, num_out,
            TILE=TILE,
        )
        return out
