import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """Extract the main diagonal of a 2D [M, N] matrix.

    The caller passes x already squeezed to a 2D square matrix (view only,
    no torch op), so the diagonal element at index i is x[i, i].
    """
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < M
    vals = tl.load(x_ptr + block * N + block, mask=mask)
    tl.store(out_ptr + block, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        ndim = len(shape)
        M = shape[-2]
        N = shape[-1]

        # Remove leading size-1 dimensions to obtain the 2D square matrix
        # (equivalent to torch.squeeze) using only shape/stride math, then
        # pass that 2D view directly to the Triton kernel.
        if ndim == 2:
            x2d = x
        else:
            x2d = x.view(M, N)

        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _squeeze_diag_kernel[grid](x2d, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
