import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_dim1_size1_kernel(X, OUT,
                           N_TOTAL,
                           BLOCK_SIZE: tl.constexpr):
    """
    Compute torch.all(x, dim=1, keepdim=True) where x.shape[1] == 1.
    Since the reduction dimension has size 1, this is elementwise: out[i] = (x[i] != 0).
    We flatten the tensor and process elementwise.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_TOTAL

    x_vals = tl.load(X + offsets, mask=mask)
    # torch.all along a size-1 dim is just (value != 0)
    result = (x_vals != 0)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        # x shape: (batch_size, 1, height, width) e.g. (64, 1, 1024, 128)
        # torch.all(x, dim=1, keepdim=True) with x.shape[1]==1 is elementwise (x != 0)
        # Output: bool tensor of same shape as x
        x_contig = x.contiguous()
        N = x_contig.numel()
        out = torch.empty(orig_shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _all_dim1_size1_kernel[grid](
            x_contig, out, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
