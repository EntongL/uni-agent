import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_reduce_dim1_kernel(
    X_ptr, OUT_ptr,
    N_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    torch.all(x, dim=1, keepdim=True) where x has shape (B, 1, H, W).
    Since dim=1 has size 1, this is elementwise: out[i] = (x[i] != 0).
    Output is stored as int8 (0 or 1), then viewed as bool in Python.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_elements

    x_vals = tl.load(X_ptr + offsets, mask=mask)
    result = (x_vals != 0).to(tl.int8)
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1)
        N = x_flat.numel()

        # Use int8 buffer then view as bool (both are 1 byte)
        out_int8 = torch.empty(N, dtype=torch.int8, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _all_reduce_dim1_kernel[grid](x_flat, out_int8, N, BLOCK_SIZE=BLOCK_SIZE)

        out_bool = out_int8.view(torch.bool).view(orig_shape)
        out = self.identity(out_bool)
        return out
