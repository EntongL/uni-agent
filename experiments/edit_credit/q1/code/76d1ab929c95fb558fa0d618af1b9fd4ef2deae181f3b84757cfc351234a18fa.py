import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr,
                    B, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Each program computes one (batch, m_tile, n_tile) block of the BMM
    # result C[b] = x[b] @ y[b] (C[m,n] = sum_k x[m,k]*y[k,n]) and
    # atomically adds the sum of that block into the scalar output.
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # x is (B, M, K); y is (B, K, N)
    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        # X[k, m] = x[m, k]
        x_tile = tl.load(x_base + offs_m[None, :] * K + k_offs[:, None],
                         mask=k_mask[:, None] & m_mask[None, :], other=0.0).to(tl.float32)
        # Y[k, n] = y[k, n]
        y_tile = tl.load(y_base + k_offs[:, None] * N + offs_n[None, :],
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x_tile[:, :, None] * y_tile[:, None, :], axis=0)

    tl.atomic_add(out_ptr, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        x = x.contiguous()
        y = y.contiguous()
        dev = x.device

        # Pad K to a multiple of BLOCK_K so the k-loop tiles are full.
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        if K % BLOCK_K != 0:
            Kp = triton.cdiv(K, BLOCK_K) * BLOCK_K
            xp = torch.zeros(B, M, Kp, dtype=x.dtype, device=dev)
            xp[:, :, :K] = x
            yp = torch.zeros(B, Kp, N, dtype=y.dtype, device=dev)
            yp[:, :K, :] = y
            x, y, K = xp, yp, Kp

        out_dtype = x.dtype if x.is_floating_point else torch.float32
        out = torch.zeros((1,), dtype=out_dtype, device=dev)
        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_sum_kernel[grid](x, y, out, B, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    B, M, K = 2, 3, 4
    x = torch.randn(B, M, K)
    y = torch.randn(B, K, M)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    out = m(x, y)
    print("ref", ref.item(), "out", out.item(), "diff", abs(ref.item() - out.item()))
