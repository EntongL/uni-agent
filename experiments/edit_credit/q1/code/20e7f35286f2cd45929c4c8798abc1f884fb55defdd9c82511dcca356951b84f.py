import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_reduce_dim1_kernel(
    X_ptr, OUT_ptr,
    N0, N1, N2, N3,  # dimensions of input: (N0, N1, N2, N3)
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute torch.all(x, dim=1, keepdim=True) where N1 is the reduction dim.
    Input shape: (N0, N1, N2, N3)
    Output shape: (N0, 1, N2, N3)
    Each program handles one (i0, i2, i3) element and reduces over N1.
    """
    pid = tl.program_id(0)
    # Total output elements: N0 * N2 * N3
    # We linearize the output index
    i3 = pid % N3
    tmp = pid // N3
    i2 = tmp % N2
    i0 = tmp // N2

    # For each output element (i0, i2, i3), we need to check all x[i0, j, i2, i3] for j in [0, N1)
    # Result is True if all are non-zero
    all_true = 1  # start with True (1)

    # Input stride: x[i0, j, i2, i3] is at offset i0*N1*N2*N3 + j*N2*N3 + i2*N3 + i3
    stride_i0 = N1 * N2 * N3
    stride_j = N2 * N3
    stride_i2 = N3
    stride_i3 = 1

    base_in = i0 * stride_i0 + i2 * stride_i2 + i3 * stride_i3
    # Load all N1 values and check if all non-zero
    for j in range(N1):
        val = tl.load(X_ptr + base_in + j * stride_j)
        # val != 0
        is_nonzero = (val != 0).to(tl.int32)
        all_true = all_true * is_nonzero
        if all_true == 0:
            break

    # Output shape (N0, 1, N2, N3), so output[i0, 0, i2, i3] is at i0*N2*N3 + i2*N3 + i3
    out_idx = i0 * N2 * N3 + i2 * N3 + i3
    tl.store(OUT_ptr + out_idx, all_true.to(tl.int8))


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
        total_out = N0 * N2 * N3

        _all_reduce_dim1_kernel[(total_out,)](
            x, out,
            N0, N1, N2, N3,
            BLOCK_SIZE=1,
        )

        return out
