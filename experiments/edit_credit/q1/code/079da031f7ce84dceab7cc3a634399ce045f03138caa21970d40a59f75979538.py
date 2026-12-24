import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_linear_glu_kernel(
    X, Y, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * K

    # acc = (x @ y)[:, n]  for n in [pid_n*BN, (pid_n+1)*BN)
    # Linear: out = (x@y) @ W^T + b  ->  out[m, j] = sum_n acc[m,n]*W[j,n] + B[j]
    # GLU: out[m, j] = a[m,j] * sigmoid(b[m,j])  where a = out[:, :N/2], b = out[:, N/2:]
    # We compute the first half of GLU outputs (j in [0, N/2)).
    # For each j in this tile, we need a[m,j] and b[m,j] = out[m, j + N/2].
    # So we need acc[m, n] for n in [pid_n*BN, ...) for a, and n in [pid_n*BN + N/2, ...) for b.

    # a part: W[j, n] for j in [pid_n*BN, ...), n in [0, K)
    # b part: W[j + N/2, n] for j in [pid_n*BN, ...), n in [0, K)
    # We loop over n in chunks of BK, accumulating both a_acc and b_acc.

    a_acc = tl.zeros((BM, BN), dtype=tl.float32)
    b_acc = tl.zeros((BM, BN), dtype=tl.float32)

    # W is (N, K) row-major: W[j, n] at W + j*K + n
    # For a: j = offs_n (the GLU output index), n = offs_k
    # For b: j = offs_n + N//2
    w_a_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # (BK, BN): W[j, n]
    w_b_ptrs = W + (offs_n[None, :] + N // 2) * K + offs_k[:, None]  # (BK, BN): W[j+N/2, n]

    for _ in range(0, K, BK):
        wa = tl.load(w_a_ptrs)
        wb = tl.load(w_b_ptrs)
        a_acc = tl.dot(acc, wa, a_acc)
        b_acc = tl.dot(acc, wb, b_acc)
        w_a_ptrs += BK
        w_b_ptrs += BK

    # add bias
    b_a = tl.load(B + offs_n)
    b_b = tl.load(B + offs_n + N // 2)
    a_acc += b_a[None, :]
    b_acc += b_b[None, :]

    # GLU
    res = a_acc * tl.sigmoid(b_acc)

    out_ptrs = OUT + offs_m[:, None] * (N // 2) + offs_n[None, :]
    tl.store(out_ptrs, res.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)  # For GLU

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape          # M=batch, K=input_size
        N = self.hidden_size * 2  # linear out features
        H = self.hidden_size      # GLU output width = N // 2

        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _mm_linear_glu_kernel[grid](
            x, y, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
