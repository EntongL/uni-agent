import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan2num_kernel(A, B, C,
                        M, N, K,
                        sam, sak,  # A strides (batch*m, m, k) -> per batch m stride, k stride
                        sbn, sbk,  # B strides
                        scm, scn,  # C strides
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    # A is (batch, M, K), B is (batch, K, N), C is (batch, M, N)
    A_base = A + b * sam
    B_base = B + b * sbn  # sbn here is batch stride for B (K*N)
    C_base = C + b * scm

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_base + offs_m[:, None] * sak + offs_k[None, :]
    # B is (K, N): element (k, n) at k*sbk + n*1 ... we pass sbk as N-stride? Let's define clearly.
    # B batch stride = sbn (full KN). Within batch: B[k, n] = k * BK_stride + n
    # Let's use: Bk stride = 1? No. B is contiguous (K, N) so B[k,n] = k*N + n.
    # We'll pass BNstride = N (row stride of B) and element stride 1.
    b_ptrs = B_base + offs_k[:, None] * sbk + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _ in tl.range(0, K, BK):
        if EVEN_K:
            a = tl.load(a_ptrs)
            bmat = tl.load(b_ptrs)
        else:
            a = tl.load(a_ptrs, mask=(offs_k[None, :] < (K - _)), other=0.0)
            bmat = tl.load(b_ptrs, mask=(offs_k[:, None] < (K - _)), other=0.0)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK * sbk

    # nan_to_num: replace NaN with 0, +inf with max, -inf with min
    acc = tl.where(tl.isnan(acc), 0.0, acc)
    fmax = tl.finfo(C.dtype.element_ty).max
    fmin = -fmax
    acc = tl.where(acc == float('inf'), fmax, acc)
    acc = tl.where(acc == float('-inf'), fmin, acc)

    c_ptrs = C_base + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(c_ptrs, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        batch, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2
        c = torch.empty((batch, M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        BK = min(triton.next_power_of_2(K), 64)
        if M < BM:
            BM = triton.next_power_of_2(max(M, 16))
        if N < BN:
            BN = triton.next_power_of_2(max(N, 16))

        EVEN_K = (K % BK) == 0

        # strides
        # A (batch, M, K) contiguous: batch stride M*K, m stride K, k stride 1
        sam = M * K
        sak = 1
        # B (batch, K, N) contiguous: batch stride K*N, k(row) stride N, n(col) stride 1
        sbn_batch = K * N
        sbk = N  # row stride of B
        # C (batch, M, N): batch stride M*N, m stride N, n stride 1
        scm = N
        scn = 1

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch)
        _bmm_nan2num_kernel[grid](
            x, y, c,
            M, N, K,
            sam, sak,
            sbn_batch, sbk,
            scm, scn,
            BM=BM, BN=BN, BK=BK,
            EVEN_K=EVEN_K,
        )
        return c
