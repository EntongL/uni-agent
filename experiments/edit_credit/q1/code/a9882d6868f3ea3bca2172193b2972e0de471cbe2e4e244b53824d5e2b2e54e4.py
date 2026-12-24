import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out, M, N, K):
    pid = tl.program_id(0)
    batch = pid

    # pointers into batch
    x1_base = X1 + batch * M * K
    x2_base = X2 + batch * K * N
    out_base = Out + batch * M * N

    # For each output element (i, j), compute sum over k of x1[i,k] * x2[k,j]
    # M=3, N=2, K=4 - small enough to do directly
    for i in range(0, M):
        for j in range(0, N):
            val = tl.zeros((1,), dtype=tl.float32)
            for k in range(0, K):
                val += tl.load(x1_base + i * K + k) * tl.load(x2_base + k * N + j)
            tl.store(out_base + i * N + j, val / 2.0)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)
        grid = (B,)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K)
        return out
