import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _torch_all_dim1_keepdim_kernel(
    X_ptr, OUT_ptr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute torch.all(x, dim=1, keepdim=True) where x has shape (N0, 1, N2, N3).
    Since the reduction dim has size 1, this is element-wise: out[i] = (x[i] != 0) as bool.
    We process the flattened tensor in blocks.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    vals = tl.load(X_ptr + offs, mask=mask)
    # torch.all over a size-1 dim: result is whether the single element is nonzero
    result = (vals != 0)
    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_contig = x.contiguous()
        total_elements = x_contig.numel()

        # Output is bool tensor with same shape (since reduction dim size=1, keepdim=True)
        out = torch.empty(orig_shape, dtype=torch.bool, device=x.device)

        x_flat_ptr = x_contig
        out_flat_ptr = out

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _torch_all_dim1_keepdim_kernel[grid](
            x_flat_ptr, out_flat_ptr,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
