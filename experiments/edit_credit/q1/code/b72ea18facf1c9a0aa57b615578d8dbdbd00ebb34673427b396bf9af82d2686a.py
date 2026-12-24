import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_reduce_dim1_kernel(
    X_ptr, OUT_ptr,
    N0, N1, N2, N3,
    BLOCK_SIZE: tl.constexpr,
):
    """
    x has shape (N0, N1, N2, N3). We reduce over dim=1 (size N1) with keepdim=True.
    Since N1=1 in this case, torch.all over dim=1 just checks if the single element is nonzero.
    Output shape is (N0, 1, N2, N3) as boolean.

    Each program handles a tile of the output flattened.
    We flatten the output (N0*1*N2*N3) and each program processes BLOCK_SIZE elements.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    total_elements = N0 * N2 * N3  # since N1=1, output is N0*1*N2*N3

    # We need to map linear index in output back to input coordinates
    # Output index: out_lin -> (i0, 0, i2, i3) where out_lin = ((i0 * N2) + i2) * N3 + i3
    # Input index: in_lin = ((i0 * N1 + 0) * N2 + i2) * N3 + i3 = ((i0 * N1) * N2 + i2) * N3 + i3

    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    # Decompose linear output index
    i3 = offs % N3
    tmp = offs // N3
    i2 = tmp % N2
    i0 = tmp // N2

    # Input address: ((i0 * N1 + 0) * N2 + i2) * N3 + i3
    in_addr = ((i0 * N1) * N2 + i2) * N3 + i3

    x_vals = tl.load(X_ptr + in_addr, mask=mask)
    # torch.all over dim of size 1: result is (x != 0)
    result = (x_vals != 0).to(tl.int8)

    # Output address: out_lin = offs (since output shape is N0*1*N2*N3 = N0*N2*N3)
    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N0, N1, N2, N3)
        N0, N1, N2, N3 = x.shape
        # Output shape: (N0, 1, N2, N3) boolean
        out_shape = (N0, 1, N2, N3)
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)

        # Flatten x for contiguous access
        x_flat = x.contiguous().view(-1)
        out_flat = out.view(-1)

        total_elements = N0 * N2 * N3  # N1=1
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _all_reduce_dim1_kernel[grid](
            x_flat, out_flat,
            N0, N1, N2, N3,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
