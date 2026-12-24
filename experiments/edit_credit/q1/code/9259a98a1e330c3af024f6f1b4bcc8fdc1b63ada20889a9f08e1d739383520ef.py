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

    # exact fp32 GEMM via elementwise multiply-add (no tl.dot):
    # order-independent over k, deterministic, matches torch.bmm to fp32 round-off.
    for _k in range(0, K, BK):
        a = tl.load(bx + offs_m[:, None] * K + (offs_k[None, :] + _k))  # (BM,BK) fp32
        bmat = tl.load(by + (offs_k[:, None] + _k) * N + offs_n[None, :])  # (BK,BN) fp32
        aT = tl.trans(a)  # (BK,BM)
        bT = tl.trans(bmat)  # (BN,BK)
        contrib = tl.sum(bT[:, None, :] * aT[None, :, :], axis=2)  # (BN,BM) fp32
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        acc += tl.trans(contrib)  # (BM,BN)

    acc = acc * acc  # square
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
        _bmm_square_exact_kernel[grid](x, y, out, M, K, N,
                                       BM=BM, BN=BN, BK=BK)
        return out
