import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_kernel(
    A_ptr, Bt_ptr, C_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    bt_batch_stride, bt_n_stride, bt_k_stride,
    c_batch_stride, c_m_stride, c_n_stride,
    DIM: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + pid_b * x_batch_stride + offs_m[:, None] * x_m_stride + offs_k[None, :] * x_k_stride
    bt_ptrs = Bt_ptr + pid_b * bt_batch_stride + offs_n[:, None] * bt_n_stride + offs_k[None, :] * bt_k_stride

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _ in range(0, BK):
        a = tl.load(a_ptrs)
        bt = tl.load(bt_ptrs)
        acc += tl.dot(a, tl.trans(bt))
        a_ptrs += BK * x_k_stride
        bt_ptrs += BK * bt_k_stride

    if DIM == 0:
        val = tl.sum((acc != 0).to(tl.int32), 0)
        c_ptrs = C_ptr + pid_b * c_batch_stride + offs_n * c_n_stride
        tl.store(c_ptrs, val)
    elif DIM == 1:
        val = tl.sum((acc != 0).to(tl.int32), 1)
        c_ptrs = C_ptr + pid_b * c_batch_stride + offs_m * c_m_stride
        tl.store(c_ptrs, val)
    else:
        val = (acc != 0).to(tl.int32)
        c_ptrs = C_ptr + pid_b * c_batch_stride + offs_m[:, None] * c_m_stride + offs_n[None, :] * c_n_stride
        tl.store(c_ptrs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape

        yT = torch.empty((B, N, K), device=x.device, dtype=x.dtype)
        for n in range(N):
            for k in range(K):
                yT[:, n, k] = y[:, k, n]

        if self.dim == 0:
            C = torch.empty((B, N), device=x.device, dtype=torch.int64)
            BM = min(32, max(16, M))
            BN = min(32, max(16, N))
            grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
            _count_nonzero_kernel[grid](
                x, yT, C,
                x.stride(0), x.stride(1), x.stride(2),
                yT.stride(0), yT.stride(1), yT.stride(2),
                C.stride(0), 1, C.stride(1),
                DIM=0, BM=BM, BN=BN, BK=K,
            )
            return C
        elif self.dim == 1:
            C = torch.empty((B, M), device=x.device, dtype=torch.int64)
            BM = min(32, max(16, M))
            BN = min(32, max(16, N))
            grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
            _count_nonzero_kernel[grid](
                x, yT, C,
                x.stride(0), x.stride(1), x.stride(2),
                yT.stride(0), yT.stride(1), yT.stride(2),
                C.stride(0), C.stride(1), 1,
                DIM=1, BM=BM, BN=BN, BK=K,
            )
            return C
        else:
            C = torch.empty((B, M, N), device=x.device, dtype=torch.int64)
            BM = min(32, max(16, M))
            BN = min(32, max(16, N))
            grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
            _count_nonzero_kernel[grid](
                x, yT, C,
                x.stride(0), x.stride(1), x.stride(2),
                yT.stride(0), yT.stride(1), yT.stride(2),
                C.stride(0), C.stride(1), C.stride(2),
                DIM=2, BM=BM, BN=BN, BK=K,
            )
            return C
