import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid

    x1_base = X1 + batch * M * K
    x2_base = X2 + batch * K * N
    out_base = Out + batch * M * N

    a = tl.load(x1_base + tl.arange(0, BM)[:, None] * K + tl.arange(0, K)[None, :],
                mask=tl.arange(0, BM)[:, None] < M, other=0.0)
    b = tl.load(x2_base + tl.arange(0, K)[:, None] * N + tl.arange(0, BN)[None, :],
                mask=tl.arange(0, BN)[None, :] < N, other=0.0)

    acc = tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    acc = acc / 2.0
    tl.store(out_base + tl.arange(0, BM)[:, None] * N + tl.arange(0, BN)[None, :],
             acc, mask=(tl.arange(0, BM)[:, None] < M) & (tl.arange(0, BN)[None, :] < N))


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)
        grid = (B,)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K=K, BM=BM, BN=BN)
        return out
