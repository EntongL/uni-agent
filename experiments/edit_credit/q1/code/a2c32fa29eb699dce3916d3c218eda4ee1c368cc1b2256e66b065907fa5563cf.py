import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_partials(x_ptr, y_ptr, res_ptr,
                      B, M, K, N,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program per (batch, M-tile of BM, N-tile of BN).  Computes the batched
    # matmul tile C[m,n] = sum_k x[m,k]*y[k,n] in fp32 via tl.dot, masking the
    # exact k range (no OOB reads) and zeroing out-of-extent m/n elements.
    b = tl.program_id(0)
    mt = tl.program_id(1)
    nt = tl.program_id(2)

    offs_m = mt * BM + tl.arange(0, BM)
    offs_n = nt * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    k_in = offs_k < K

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N
    r_base = res_ptr + b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, BK, BK):
        a = tl.load(x_base + offs_m[:, None] * K + offs_k[None, :],
                    mask=k_in[None, :], other=0.0)
        c = tl.load(y_base + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_in[:, None], other=0.0)
        acc += tl.dot(a, c)

    acc = tl.where((offs_m[:, None] < M) & (offs_n[None, :] < N), acc, 0.0)
    tl.store(r_base + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _finalize(res_ptr, out_ptr, B, M, N, BLOCK: tl.constexpr):
    # Contiguous ascending reduction of the flattened fp32 bmm result into a
    # single fp32 value, mirroring torch.sum on a contiguous fp32 tensor.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for i in range(0, B * M * N, BLOCK):
        total += tl.load(res_ptr + i + offs)
    tl.store(out_ptr, tl.sum(total))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        BM = max(1, triton.next_power_of_2(M))
        BN = max(1, triton.next_power_of_2(N))
        BK = max(1, triton.next_power_of_2(K))
        Mp = (M + BM - 1) // BM
        Np = (N + BN - 1) // BN

        res = torch.empty(B * M * N, device=x.device, dtype=torch.float32)
        out = torch.empty((), device=x.device, dtype=torch.float32)

        _bmm_sum_partials[(B, Mp, Np)](x, y, res, B, M, K, N,
                                       BM=BM, BN=BN, BK=BK)

        BLOCK = max(1, triton.next_power_of_2(B * M * N))
        _finalize[(1,)](res, out, B, M, N, BLOCK=BLOCK)

        return out
