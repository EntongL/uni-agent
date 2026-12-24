import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, K, stride_diag, inv_k, BLOCK_SIZE: tl.constexpr):
    # Single program walks the main diagonal of a 2D matrix and reduces it to its mean.
    # reference: out = torch.mean(torch.diag(x))  where x is 2D (M, N), diagonal length K = min(M, N).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    # diagonal element (i, i) advances by stride_row + stride_col in element units per step
    ptrs = X + offs * stride_diag
    vals = tl.load(ptrs, mask=mask, other=0.0)
    total = tl.sum(vals)
    mean = total * inv_k
    tl.store(OUT, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        K = M if M < N else N
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        inv_k = 1.0 / float(K)
        stride_diag = x.stride(0) + x.stride(1)
        _diag_mean_kernel[(1,)](x, out, K, stride_diag, inv_k, BLOCK_SIZE=BLOCK_SIZE)
        return out
