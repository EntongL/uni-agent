import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(X, Y, OUT,
                B, M, K, N,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_out = mask_m[:, None] & mask_n[None, :]

    xb_base = X + pid_b * (M * K)
    yb_base = Y + pid_b * (K * N)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        offs_k = kk + tl.arange(0, BK)
        x_ptrs = xb_base + offs_m[:, None] * K + offs_k[None, :]
        y_ptrs = yb_base + offs_k[:, None] * N + offs_n[None, :]
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        y_tile = tl.load(y_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, y_tile, acc)

    out_ptrs = OUT + pid_b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_out)


@triton.jit
def _reduce_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, total, BLOCK_SIZE):
        idx = start + offs
        mask = idx < total
        v = tl.load(X + idx, mask=mask, other=0.0)
        s += v
    tl.atomic_add(OUT, tl.sum(s))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        x = x.contiguous()
        y = y.contiguous()

        res = torch.empty((B, M, N), device=x.device, dtype=torch.float32)

        BM = max(16, min(64, triton.next_power_of_2(M)))
        BN = max(16, min(64, triton.next_power_of_2(N)))
        BK = max(16, min(64, triton.next_power_of_2(K)))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_kernel[grid](x, y, res, B, M, K, N, BM=BM, BN=BN, BK=BK)

        out = torch.zeros((), device=x.device, dtype=torch.float32)
        total = B * M * N
        BLOCK_SIZE = 1024
        _reduce_kernel[(1,)](res, out, total, BLOCK_SIZE=BLOCK_SIZE)

        return out


if __name__ == "__main__":
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 3)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    out = m(x, y)
    print("ref", ref.item(), "new", out.item())
