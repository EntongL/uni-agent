import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, OUT,
                       M, N, K,
                       stride_xb, stride_xm, stride_xk,
                       stride_yb, stride_yn, stride_yk,
                       stride_ob, stride_om, stride_on,
                       BLOCK_SIZE_M: tl.constexpr,
                       BLOCK_SIZE_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = X + pid_b * stride_xb + offs_m * stride_xm
    y_base = Y + pid_b * stride_yb + offs_n * stride_yn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=X.dtype.element_ty)
    for k in tl.range(0, K):
        xv = tl.load(x_base + k * stride_xk, mask=m_mask, other=0.0)
        yv = tl.load(y_base + k * stride_yk, mask=n_mask, other=0.0)
        acc += xv[:, None] * yv[None, :]

    acc = acc * acc

    out_ptrs = OUT + pid_b * stride_ob + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BLOCK_SIZE_M = max(1, triton.next_power_of_2(M))
        BLOCK_SIZE_N = max(1, triton.next_power_of_2(N))

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N), B)
        _bmm_square_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )
        return out
