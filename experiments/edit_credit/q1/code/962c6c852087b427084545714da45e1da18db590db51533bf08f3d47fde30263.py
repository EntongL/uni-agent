import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X_ptr, OUT_ptr, M, N, K, BLOCK_SIZE: tl.constexpr):
    # Single program computes mean of diagonal elements x[i, i] for i in [0, K)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    # diagonal element x[i, i] is at flat index i * N + i
    x_ptrs = X_ptr + offs * N + offs
    vals = tl.load(x_ptrs, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    mean = total / K
    tl.store(OUT_ptr, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = min(M, N)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(K, 1))
        _diag_mean_kernel[(1,)](x, out, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
