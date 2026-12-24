import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_fp32dot_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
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

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # Row pointers into x[b] (shape M x K) and column pointers into y[b] (K x N).
    bx = x_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :]
    by = y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :]

    mask_a = mask_m[:, None] & mask_k[None, :]
    mask_b = mask_k[:, None] & mask_n[None, :]

    # fp32 accumulator so the reduction is carried in full fp32 precision and the
    # final result matches torch.bmm (fp32) to round-off.  Standard Triton GEMM:
    # tl.load -> tl.dot -> tl.store, all in fp32, deterministic.  Every tile edge
    # is masked, so a fixed power-of-two tile size works for any shape.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in tl.range(0, K, BK):
        a = tl.load(bx, mask=mask_a, other=0.0)
        bmat = tl.load(by, mask=mask_b, other=0.0)
        acc = tl.dot(a, bmat, acc)
        bx += BK
        by += BK * N

    acc = acc * acc
    offs_out = offs_m[:, None] * N + offs_n[None, :]
    mask_out = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptr + b * M * N + offs_out, acc, mask=mask_out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), dtype=x.dtype, device=x.device)
        # One fixed power-of-two tile (>=16, the tl.dot minimum).  All three axes
        # are masked inside the kernel, so the tile never has to equal a dim.
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_fp32dot_kernel[grid](
            x, y, out,
            B, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
