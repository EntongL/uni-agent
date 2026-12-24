import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, R, num_stores, BLOCK_SIZE: tl.constexpr):
    """Store x[row, col] for col >= row (row-major upper-triangular order)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_block = offs < num_stores

    # per-column inverse triangular scan:
    #   row = N - 1 - (c * (c + 1)) // 2   where c = N - 1 - col
    col = (R * (R + 1)) // 2 - offs
    c = (R - 1) - col
    c2 = c * (c + 1)
    row = (R - 1) - (c2 // 2)
    xval = tl.load(x_ptr + row * N + col, mask=in_block)
    tl.store(out_ptr + offs, xval, mask=in_block)


def _kernel_forward(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    if M != N:
        return None
    R = M
    num_stores = R * (R + 1) // 2
    out = torch.empty((num_stores,), device=x.device, dtype=x.dtype)
    BLOCK_SIZE = 64
    grid = (triton.cdiv(num_stores, BLOCK_SIZE),)
    _triu_masked_select_kernel[grid](x, out, M, N, R, num_stores, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2 and x.shape[0] == x.shape[1]:
            res = _kernel_forward(x)
            if res is not None:
                return res
        # generic fallback for any other shape
        mask = torch.triu(torch.ones_like(x)) == 1
        return torch.masked_select(x, mask)
