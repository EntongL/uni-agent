import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out, B, M, N, K):
    # each program handles one batch element
    b = tl.program_id(0)
    acc = tl.zeros((M, N), dtype=X1.dtype)
    for k in range(0, K):
        a = tl.load(X1 + b * M * K + tl.arange(0, M) * K + k)
        bv = tl.load(X2 + b * K * N + k * N + tl.arange(0, N))
        acc += a[:, None] * bv[None, :]
    tl.store(Out + b * M * N + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], acc / 2.0)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        out = torch.empty((x1.shape[0], x1.shape[1], x2.shape[2]), dtype=x1.dtype, device=x1.device)
        B, M, K = x1.shape
        N = x2.shape[2]
        _bmm_div_kernel[(B,)](x1, x2, out, B, M, N, K)
        return out
