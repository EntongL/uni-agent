import torch
import triton
import triton.language as tl


@triton.jit
def _permute_clamp_kernel(
    X_ptr, OUT_ptr,
    IN_D0, IN_D1, IN_D2, IN_D3,
    OUT_D0, OUT_D1, OUT_D2, OUT_D3,
    min_val, max_val,
    TOTAL_OUT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < TOTAL_OUT

    # Decompose flat output index into (o0, o1, o2, o3)
    o3 = offsets % OUT_D3
    tmp = offsets // OUT_D3
    o2 = tmp % OUT_D2
    tmp = tmp // OUT_D2
    o1 = tmp % OUT_D1
    o0 = tmp // OUT_D1

    # For permute_dims=[0,2,3,1]: input index = (o0, o3, o1, o2)
    flat_in = ((o0.to(tl.int64) * IN_D1 + o3) * IN_D2 + o1) * IN_D3 + o2

    x_val = tl.load(X_ptr + flat_in, mask=mask)
    x_val = tl.maximum(x_val, min_val)
    x_val = tl.minimum(x_val, max_val)
    tl.store(OUT_ptr + offsets, x_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, permute_dims, min_val, max_val):
        super(ModelNew, self).__init__()
        self.permute_dims = permute_dims
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        in_shape = x.shape
        out_shape = tuple(in_shape[d] for d in self.permute_dims)

        IN_D0, IN_D1, IN_D2, IN_D3 = in_shape
        OUT_D0, OUT_D1, OUT_D2, OUT_D3 = out_shape
        TOTAL_OUT = OUT_D0 * OUT_D1 * OUT_D2 * OUT_D3

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(TOTAL_OUT, BLOCK_SIZE),)

        _permute_clamp_kernel[grid](
            x, out,
            IN_D0, IN_D1, IN_D2, IN_D3,
            OUT_D0, OUT_D1, OUT_D2, OUT_D3,
            self.min_val, self.max_val,
            TOTAL_OUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
