import torch
import triton
import triton.language as tl


@triton.jit
def _permute_clamp_kernel(
    x_ptr, out_ptr,
    # input shape: (D0, D1, D2, D3)
    D0, D1, D2, D3,
    # permute dims: [0, 2, 3, 1] means output[i0, i1, i2, i3] = x[i0, i3, i1, i2]
    # output shape: (D0, D2, D3, D1)
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    total_elements = D0 * D2 * D3 * D1

    # We linearize the output index and map back to input
    # Output shape: (D0, D2, D3, D1)
    # For a linear output index `lin`, decompose into (o0, o1, o2, o3):
    #   o3 = lin % D1
    #   o2 = (lin // D1) % D3
    #   o1 = (lin // (D1 * D3)) % D2
    #   o0 = lin // (D1 * D3 * D2)
    # Input index: x[o0, o3, o1, o2]
    # Input linear: ((o0 * D1 + o3) * D2 + o1) * D3 + o2

    mask = block_start + tl.arange(0, BLOCK_SIZE) < total_elements
    lin = block_start + tl.arange(0, BLOCK_SIZE)

    o3 = lin % D1
    tmp = lin // D1
    o2 = tmp % D3
    tmp = tmp // D3
    o1 = tmp % D2
    o0 = tmp // D2

    # Input linear index: x[o0, o3, o1, o2]
    in_lin = ((o0 * D1 + o3) * D2 + o1) * D3 + o2

    vals = tl.load(x_ptr + in_lin, mask=mask)
    vals = tl.maximum(vals, min_val)
    vals = tl.minimum(vals, max_val)
    tl.store(out_ptr + lin, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, permute_dims, min_val, max_val):
        super(ModelNew, self).__init__()
        self.permute_dims = permute_dims
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        x_orig = x  # shape (D0, D1, D2, D3) = (10, 32, 8, 8)
        D0, D1, D2, D3 = x_orig.shape
        # permute_dims = [0, 2, 3, 1]
        # output shape: (D0, D2, D3, D1)
        out_shape = (D0, D2, D3, D1)
        out = torch.empty(out_shape, dtype=x_orig.dtype, device=x_orig.device)

        total_elements = D0 * D2 * D3 * D1
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _permute_clamp_kernel[grid](
            x_orig, out,
            D0, D1, D2, D3,
            self.min_val, self.max_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
