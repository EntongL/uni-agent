import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    X_ptr, Y_ptr, C_ptr,
    K,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    c_batch_stride, c_n_stride,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = tl.arange(0, 64)
    offs_n = tl.arange(0, 64)
    offs_k = tl.arange(0, K)

    xb = X_ptr + pid_b * x_batch_stride + offs_m[:, None] * x_m_stride + offs_k[None, :] * x_k_stride
    yb = Y_ptr + pid_b * y_batch_stride + offs_n[:, None] * y_n_stride + offs_k[None, :] * y_k_stride

    A = tl.load(xb)
    Bt = tl.load(yb)

    Cmat = tl.dot(A, tl.trans(Bt))

    nz = tl.sum((Cmat != 0).to(tl.int32), 1)

    cp = C_ptr + pid_b * c_batch_stride + offs_n * c_n_stride
    tl.store(cp, nz)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape

        if self.dim == 0:
            C = torch.empty((B, M), device=x.device, dtype=torch.int64)
            grid = (1, N, B)
            _bmm_count_nonzero_kernel[grid](
                x, y, C,
                K,
                x.stride(0), x.stride(1), x.stride(2),
                y.stride(0), y.stride(2), y.stride(1),
                C.stride(0), 1,
            )
            return C
        elif self.dim == 1:
            C = torch.empty((B, N), device=x.device, dtype=torch.int64)
            grid = (M, 1, B)
            _bmm_count_nonzero_kernel[grid](
                x, y, C,
                K,
                x.stride(0), x.stride(2), x.stride(1),
                y.stride(0), y.stride(1), y.stride(2),
                C.stride(0), 1,
            )
            return C
        else:
            C = torch.empty((B, M, N), device=x.device, dtype=torch.int64)
            grid = (M, N, B)
            _bmm_count_nonzero_kernel[grid](
                x, y, C,
                K,
                x.stride(0), x.stride(1), x.stride(2),
                y.stride(0), y.stride(2), y.stride(1),
                C.stride(0), C.stride(1),
            )
            return C
