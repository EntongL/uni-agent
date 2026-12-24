import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan2num_kernel(A, B, C,
                        M, N, K,
                        a_batch_stride, a_m_stride,
                        b_batch_stride, b_k_stride,
                        c_batch_stride, c_m_stride,
                        FLT_MAX, NEG_FLT_MAX,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    # A: (batch, M, K) contiguous within batch: A[b][m][k] = A + b*a_batch_stride + m*a_m_stride + k
    # B: (batch, K, N) contiguous within batch: B[b][k][n] = B + b*b_batch_stride + k*b_k_stride + n
    # C: (batch, M, N) contiguous within batch: C[b][m][n] = C + b*c_batch_stride + m*c_m_stride + n

    A_base = A + b * a_batch_stride
    B_base = B + b * b_batch_stride
    C_base = C + b * c_batch_stride

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # A tile: (BM, BK) -> A[m, k] = A_base + m * a_m_stride + k
    a_ptrs = A_base + offs_m[:, None] * a_m_stride + offs_k[None, :]
    # B tile: (BK, BN) -> B[k, n] = B_base + k * b_k_stride + n
    b_ptrs = B_base + offs_k[:, None] * b_k_stride + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _ in tl.range(0, K, BK):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc += tl.dot(a, bmat)
        a_ptrs += BK  # advance k by BK (k-stride is 1)
        b_ptrs += BK * b_k_stride  # advance k by BK rows

    # nan_to_num: replace NaN with 0, +inf with FLT_MAX, -inf with NEG_FLT_MAX
    isnan_mask = (acc != acc)
    acc = tl.where(isnan_mask, 0.0, acc)
    prod0 = acc * 0.0
    isposinf = (prod0 != 0.0) & (acc > 0)
    isneginf = (prod0 != 0.0) & (acc < 0)
    acc = tl.where(isposinf, FLT_MAX, acc)
    acc = tl.where(isneginf, NEG_FLT_MAX, acc)

    c_ptrs = C_base + offs_m[:, None] * c_m_stride + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        batch, M, K = x.shape
        _, K2, N = y.shape
        c = torch.empty((batch, M, N), device=x.device, dtype=x.dtype)

        BM = 128
        BN = 128
        BK = 64

        # A: (batch, M, K) contiguous
        a_batch_stride = M * K
        a_m_stride = K  # stride between consecutive m rows

        # B: (batch, K, N) contiguous
        b_batch_stride = K * N
        b_k_stride = N  # stride between consecutive k rows

        # C: (batch, M, N) contiguous
        c_batch_stride = M * N
        c_m_stride = N  # stride between consecutive m rows

        finfo = torch.finfo(x.dtype)
        FLT_MAX = finfo.max
        NEG_FLT_MAX = -finfo.max

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch)
        _bmm_nan2num_kernel[grid](
            x, y, c,
            M, N, K,
            a_batch_stride, a_m_stride,
            b_batch_stride, b_k_stride,
            c_batch_stride, c_m_stride,
            FLT_MAX, NEG_FLT_MAX,
            BM=BM, BN=BN, BK=BK,
        )
        return c
