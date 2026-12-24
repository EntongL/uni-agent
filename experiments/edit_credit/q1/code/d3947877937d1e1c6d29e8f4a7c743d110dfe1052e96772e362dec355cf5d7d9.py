import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, OUT,
                    B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    # fp32 batched matmul X[b] (BM x BK) @ Y[b] (BK x BN), then sum the whole
    # (B, M, N) result. No tl.dot (would downcast to fp16). K is reduced
    # explicitly in fp32. Padded lanes are exactly 0, so masked lanes cannot
    # inject NaN/Inf into the sum.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    xb_base = X + pid_b * (M * K)
    yb_base = Y + pid_b * (K * N)

    # Exact power-of-2 tiles: masked lanes are filled with 0.0 before the
    # multiply, so they contribute exactly 0 to every product/sum.
    x_ptrs = xb_base + offs_m[:, None] * K + offs_k[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
    y_ptrs = yb_base + offs_k[:, None] * N + offs_n[None, :]
    y_tile = tl.load(y_ptrs, mask=mask_n[None, :], other=0.0)

    # acc[m, n] = sum_k x[m, k] * y[k, n]
    acc = tl.sum(x_tile[:, :, None] * y_tile[None, :, :], axis=1)  # (BM, BN)
    partial = tl.sum(acc)
    tl.atomic_add(OUT, partial)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        # Promote to fp32 so masked lanes are exactly 0.0 and the reduction
        # matches torch.bmm's fp32 accumulation regardless of input dtype.
        x32 = x.to(torch.float32).contiguous()
        y32 = y.to(torch.float32).contiguous()

        out = torch.zeros((), device=x.device, dtype=torch.float32)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x32, y32, out, B, M, K, N, BM=BM, BK=BK, BN=BN)

        return out


if __name__ == "__main__":
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 3)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    out = m(x, y)
    print("ref", ref.item(), "new", out.item())
