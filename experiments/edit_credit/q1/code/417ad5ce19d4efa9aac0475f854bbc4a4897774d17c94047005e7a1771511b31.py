import torch
import triton
import triton.language as tl


@triton.jit
def _permute_clip_kernel(
    x_ptr, out_ptr,
    M0, M1, M2, M3,  # input shape dims
    N0, N1, N2, N3,  # output shape dims
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    total_elems = N0 * N1 * N2 * N3

    # Linear index in output space
    idx = block_start + tl.arange(0, BLOCK_SIZE)
    mask = idx < total_elems

    # Decompose linear output index into (o0, o1, o2, o3)
    # output shape: (N0, N1, N2, N3) = (10, 8, 8, 32)
    o3 = idx % N3
    tmp = idx // N3
    o2 = tmp % N2
    tmp = tmp // N2
    o1 = tmp % N1
    o0 = tmp // N1

    # permute_dims = [0, 2, 3, 1]
    # output[i0, i1, i2, i3] = x[i0, i3, i1, i2]
    # So input coords: i0=o0, i1=o3, i2=o1, i3=o2
    in_d0 = o0
    in_d1 = o3
    in_d2 = o1
    in_d3 = o2

    # Linear index in input space: input shape (M0, M1, M2, M3) = (10, 32, 8, 8)
    in_linear = ((in_d0 * M1 + in_d1) * M2 + in_d2) * M3 + in_d3

    x_val = tl.load(x_ptr + in_linear, mask=mask)
    # Clip
    x_val = tl.maximum(x_val, min_val)
    x_val = tl.minimum(x_val, max_val)
    tl.store(out_ptr + idx, x_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, permute_dims, min_val, max_val):
        super(ModelNew, self).__init__()
        self.permute_dims = permute_dims
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        input_shape = x.shape
        # Compute output shape from permute_dims
        out_shape = tuple(input_shape[d] for d in self.permute_dims)
        x_out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        M0, M1, M2, M3 = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
        N0, N1, N2, N3 = out_shape[0], out_shape[1], out_shape[2], out_shape[3]

        total_elems = N0 * N1 * N2 * N3
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)

        _permute_clip_kernel[grid](
            x, x_out,
            M0, M1, M2, M3,
            N0, N1, N2, N3,
            self.min_val, self.max_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return x_out
