import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(
    X_ptr, Y_ptr, C_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    c_batch_stride, c_m_stride, c_n_stride,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + pid_b * x_batch_stride + offs_m[:, None] * x_m_stride + offs_k[None, :] * x_k_stride
    y_ptrs = Y_ptr + pid_b * y_batch_stride + offs_k[:, None] * y_k_stride + offs_n[None, :] * y_n_stride

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK * x_k_stride
        y_ptrs += BK * y_k_stride

    c_ptrs = C_ptr + pid_b * c_batch_stride + offs_m[:, None] * c_m_stride + offs_n[None, :] * c_n_stride
    tl.store(c_ptrs, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        BM = min(32, max(16, M))
        BN = min(32, max(16, N))
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
        C = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
        _bmm_kernel[grid](
            x, y, C,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(2), y.stride(1),
            C.stride(0), C.stride(1), C.stride(2),
            BM=BM, BN=BN, BK=K,
        )
        return C
