import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, OUT, N, L, BLOCK_SIZE: tl.constexpr):
    """
    X: 2D tensor of shape (M, N), row-major contiguous.
    OUT: 1D tensor of shape (L,) where L = min(M, N).
    out[i] = 1 if x[i, i] == -inf else 0   (i.e. isneginf(x)[i, i])
    Vectorized over L diagonal positions, looping tiles with num_programs.
    """
    base = tl.program_id(0) * BLOCK_SIZE
    for k in range(base, L, tl.num_programs(0) * BLOCK_SIZE):
        offs = k + tl.arange(0, BLOCK_SIZE)
        mask = offs < L
        x = tl.load(X + offs * (N + 1), mask=mask, other=0.0)
        val = (x == float("-inf")).to(tl.int32)
        tl.store(OUT + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        L = M if M < N else N
        out = torch.empty(L, device=x.device, dtype=torch.int32)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(L, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, N, L, BLOCK_SIZE=BLOCK_SIZE)
        return out
