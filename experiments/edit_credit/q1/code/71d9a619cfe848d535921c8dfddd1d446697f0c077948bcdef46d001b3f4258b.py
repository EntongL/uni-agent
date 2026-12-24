import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, OUT, K, N, BLOCK_SIZE: tl.constexpr):
    # Reference: x = torch.isneginf(x); return torch.diag(x)
    # On this torch build torch.diag returns the PRIMARY diagonal as a 1-D
    # vector of length min(M, N).  x is (M, N); the k-th element is x[k, k].
    # out[k] = 1.0 if x[k, k] == -inf else 0.0
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    # element x[k, k]
    xv = tl.load(X + offs * N + offs, mask=mask, other=float("inf"))
    isneg = tl.where(xv == float("-inf"), 1.0, 0.0)
    tl.store(OUT + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        K = min(M, N)
        out = torch.empty((K,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(K, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, K, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
