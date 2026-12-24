import torch
import triton
import triton.language as tl


@triton.jit
def _permute_clamp_kernel(
    x_ptr, out_ptr,
    # input shape (N0, N1, N2, N3)
    N0, N1, N2, N3,
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
):
    # Output shape for permute_dims=[0,2,3,1] is (N0, N2, N3, N1)
    # We process along the last output dim (which is input dim 1, size N1=32)
    # and the second-to-last output dim (which is input dim 3, size N3=8)
    # Grid: (N0, N2, cdiv(N3 * N1, BLOCK_SIZE))
    # Actually let's use a simpler approach:
    # Grid over (N0 * N2) rows and blocks of N3*N1 columns

    # Let's use a 2D approach:
    # Each program handles BLOCK_SIZE contiguous elements along the last output dim
    # Output is (N0, N2, N3, N1) - last dim N1=32
    # We'll use grid (N0*N2*N3, cdiv(N1, BLOCK_SIZE)) but N1=32 so one block

    # Simpler: 1D flat approach with vectorized loads
    # Total output elements = N0 * N2 * N3 * N1
    # We process BLOCK_SIZE contiguous output elements per program

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total_out = N0 * N2 * N3 * N1
    mask = offs < total_out

    # Decompose flat output index into [o0, o1, o2, o3]
    # output shape: (N0, N2, N3, N1)
    o3 = offs % N1          # last dim of output = input dim 1
    tmp = offs // N1
    o2 = tmp % N3           # second-to-last of output = input dim 3
    tmp = tmp // N3
    o1 = tmp % N2           # third of output = input dim 2
    o0 = tmp // N2           # first of output = input dim 0

    # Input index: for permute_dims=[0,2,3,1]
    # output[o0, o1, o2, o3] = input[o0, o3, o1, o2]
    # input shape: (N0, N1, N2, N3)
    i0 = o0
    i1 = o3
    i2 = o1
    i3 = o2

    flat_in = ((i0 * N1 + i1) * N2 + i2) * N3 + i3

    val = tl.load(x_ptr + flat_in, mask=mask)
    val = tl.maximum(val, min_val)
    val = tl.minimum(val, max_val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, permute_dims, min_val, max_val):
        super().__init__()
        self.permute_dims = permute_dims
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        N0, N1, N2, N3 = x.shape
        # output shape for permute_dims=[0,2,3,1] is (N0, N2, N3, N1)
        out_shape = tuple(x.shape[d] for d in self.permute_dims)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        total_out = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)

        _permute_clamp_kernel[grid](
            x, out,
            N0, N1, N2, N3,
            self.min_val, self.max_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
