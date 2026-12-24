import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X_ptr, Y_ptr, Out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    x_base = X_ptr + b * (M * K)
    y_base = Y_ptr + b * (K * N)
    out_base = Out_ptr + b * (M * N)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs)
        bt = tl.load(b_ptrs)
        acc = tl.dot(a, bt, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    acc = acc * acc

    c_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dev = x.device

        # Pad to the 16-minimum tl.dot block shape; zero padding is harmless.
        Mp = max(16, _next_pow2(M))
        Np = max(16, _next_pow2(N))
        Kp = max(16, _next_pow2(K))

        xpad = torch.zeros((B, Mp, Kp), device=dev, dtype=x.dtype)
        xpad[:, :M, :K] = x
        ypad = torch.zeros((B, Kp, Np), device=dev, dtype=y.dtype)
        ypad[:, :K, :N] = y

        out = torch.empty((B, M, N), device=dev, dtype=x.dtype)

        BM = Mp
        BN = Np
        BK = Kp
        grid = (Mp // BM, Np // BN, B)
        _bmm_square_kernel[grid](xpad, ypad, out, Mp, Kp, Np,
                                 BM=BM, BN=BN, BK=BK)
        return out
