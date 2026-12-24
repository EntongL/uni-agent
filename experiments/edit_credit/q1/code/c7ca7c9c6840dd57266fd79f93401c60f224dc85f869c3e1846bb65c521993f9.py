import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    # Diagonal element (k, k): linear offset k*N + k
    ptr = offs * N + offs
    x = tl.load(X + ptr, mask=mask)
    isneg = x == float("-inf")
    tl.store(Out + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        m = x.shape[0]
        n = x.shape[1]
        out = torch.empty(m, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(m, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, m, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
