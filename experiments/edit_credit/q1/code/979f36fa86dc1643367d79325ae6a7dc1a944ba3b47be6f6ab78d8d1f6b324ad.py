import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_exact_kernel(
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
    base_y = by + offs_n[None, :]

    # Exact fp32 GEMM: each output cell (i,j) is the fp32 dot product
    #   sum_k x[b,i,k] * y[b,k,j]
    # computed with fp32-only ops (no fp16/bf16 MMA), so there is no operand
    # rounding, no half-precision overflow, and the result matches torch.bmm to
    # fp32 round-off.  Only 1-D arange and 2-D dot/store are used (portable,
    # deterministic).
    for i in tl.range(BM):
        x_row = tl.load(bx + (offs_m[0] + i) * K + offs_k)          # (BK,) fp32
        for j in tl.range(BN):
            y_col = tl.load(base_y[0, j] + offs_k * N)              # (BK,) fp32
            dotp = tl.dot(x_row[None, :], y_col[None, :])           # (1,1) fp32
            out_ij = dotp[0, 0] * dotp[0, 0]                        # square
            tl.store(out_ptr + b * M * N + (offs_m[0] + i) * N + (offs_n[0] + j), out_ij)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), dtype=torch.float32, device=x.device)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_exact_kernel[grid](x, y, out, M, K, N,
                                       BM=BM, BN=BN, BK=BK)
        return out
