import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(X, W, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK * N

    result = -acc.to(OUT.dtype.element_ty)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        w = self.weight
        if x.dim() == 1:
            x2d = x.unsqueeze(0)
        else:
            x2d = x
        M = x2d.shape[0]
        K = x2d.shape[1]
        N = w.shape[1]

        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_neg_kernel[grid](x2d, w, out, M, N, K, BM=BM, BN=BN, BK=BK)

        if x.dim() == 1:
            return out.squeeze(0)
        return out
