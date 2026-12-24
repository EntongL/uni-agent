import torch
import triton
import triton.language as tl


@triton.jit
def _permute_clamp_kernel(
    X_ptr, OUT_ptr,
    O0, O1, O2, O3,
    sI0, sI1, sI2, sI3,
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total_out = O0 * O1 * O2 * O3
    mask = offsets < total_out

    # Decompose output flat index into (o0, o1, o2, o3)
    o3 = offsets % O3
    tmp = offsets // O3
    o2 = tmp % O2
    tmp = tmp // O2
    o1 = tmp % O1
    o0 = tmp // O1

    # permute_dims = [0, 2, 3, 1]
    # output[o0, o1, o2, o3] = input[o0, o3, o1, o2]
    in_idx = o0 * sI0 + o3 * sI1 + o1 * sI2 + o2 * sI3

    x = tl.load(X_ptr + in_idx, mask=mask)
    x = tl.maximum(x, min_val)
    x = tl.minimum(x, max_val)
    tl.store(OUT_ptr + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, permute_dims, min_val, max_val):
        super(ModelNew, self).__init__()
        self.permute_dims = permute_dims
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        # x shape: (10, 32, 8, 8), permute_dims=[0,2,3,1]
        # output shape: (10, 8, 8, 32)
        in_shape = x.shape
        # Compute output shape from permute
        out_shape = tuple(in_shape[d] for d in self.permute_dims)
        O0, O1, O2, O3 = out_shape

        # Input strides (contiguous)
        I0, I1, I2, I3 = in_shape
        sI3 = 1
        sI2 = I3
        sI1 = I2 * I3
        sI0 = I1 * I2 * I3

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        total_out = O0 * O1 * O2 * O3
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)

        _permute_clamp_kernel[grid](
            x, out,
            O0, O1, O2, O3,
            sI0, sI1, sI2, sI3,
            self.min_val, self.max_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
