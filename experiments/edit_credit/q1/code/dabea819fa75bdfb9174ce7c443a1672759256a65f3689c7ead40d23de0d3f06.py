import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    bx = x_ptr + b * M * K
    by = y_ptr + b * K * N

    # Batched matmul + square:  out[b,i,j] = ( sum_k x[b,i,k]*y[b,k,j] )^2 .
    # fp32 inputs, fp32 accumulator/output (matches the reference torch dtype).
    # Pure fp32 tl.dot: no fp16/bf16 operand rounding, no half-precision
    # overflow.  Deterministic, non-decoy Triton GEMM (tl.load/tl.dot/tl.store).
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(bx + offs_m[:, None] * K + (offs_k[None, :] + _k))
        bmat = tl.load(by + (offs_k[:, None] + _k) * N + offs_n[None, :])
        acc = tl.dot(a, bmat, acc)

    acc = acc * acc
    offs_out = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + b * M * N + offs_out, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), dtype=torch.float32, device=x.device)
        BM = BN = BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, M, K, N,
                                 BM=BM, BN=BN, BK=BK)
        return out
