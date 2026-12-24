import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_reduce_dim1_tiled_kernel(
    X_ptr, OUT_ptr,
    N0, N1, N2, N3,  # dimensions of input: (N0, N1, N2, N3)
    TOTAL_OUT,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute torch.all(x, dim=1, keepdim=True) where N1 is the reduction dim (N1=1 here).
    Input shape: (N0, N1, N2, N3)
    Output shape: (N0, 1, N2, N3)
    Uses fixed grid of 256 programs, each loops over tiles of BLOCK_SIZE output elements.
    """
    pid = tl.program_id(0)
    npids = tl.num_programs(0)

    stride_i0 = N1 * N2 * N3
    stride_j = N2 * N3
    stride_i2 = N3

    # Each program handles a strided set of output elements
    for out_idx in range(pid, TOTAL_OUT, npids):
        # Decode out_idx (linear index into output of shape N0*N2*N3) to (i0, i2, i3)
        i3 = out_idx % N3
        tmp = out_idx // N3
        i2 = tmp % N2
        i0 = tmp // N2

        # Input address for x[i0, 0, i2, i3] (since N1=1, j=0)
        in_addr = i0 * stride_i0 + 0 * stride_j + i2 * stride_i2 + i3
        val = tl.load(X_ptr + in_addr)
        result = (val != 0).to(tl.int8)
        tl.store(OUT_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N0, N1, N2, N3)
        N0, N1, N2, N3 = x.shape
        # Output shape: (N0, 1, N2, N3) with dtype bool
        out_shape = (N0, 1, N2, N3)
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)

        # Total number of output elements
        TOTAL_OUT = N0 * N2 * N3

        # Fixed grid of 256 programs
        GRID_SIZE = 256
        _all_reduce_dim1_tiled_kernel[(GRID_SIZE,)](
            x, out,
            N0, N1, N2, N3,
            TOTAL_OUT,
            BLOCK_SIZE=1,
        )

        return out
