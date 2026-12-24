import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, OUT, M, N, D, BLOCK_SIZE: tl.constexpr):
    row0 = tl.program_id(0)
    offs = row0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    # x is 2D (M, N); row-major, row i starts at i * N
    xptr = X + offs * N + offs
    vals = tl.load(xptr, mask=mask)
    res = (vals == float("-inf")).to(tl.float32)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(
            torch.tensor(torch.full(tensor_shape, float("-inf")))
        )

    def forward(self, x):
        M, N = x.shape
        D = min(M, N)
        out = torch.empty((D,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(D, 1))
        grid = (triton.cdiv(D, BLOCK_SIZE),)
        isneginf_diag_kernel[grid](x, out, M, N, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
