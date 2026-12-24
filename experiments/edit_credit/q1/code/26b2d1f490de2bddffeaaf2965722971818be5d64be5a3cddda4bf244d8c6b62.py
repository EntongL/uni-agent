import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """Extract the main diagonal of a 2D [M, N] matrix (post-squeeze).

    For the reference input (1,1,3,3) -> squeeze -> (3,3) -> diag -> (3,),
    the diagonal element at index i is x[i, i].
    """
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < M
    vals = tl.load(x_ptr + block * N + block, mask=mask)
    tl.store(out_ptr + block, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        M, N = x.shape
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _squeeze_diag_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
