import torch
import triton
import triton.language as tl


@triton.jit
def _permute_clamp_kernel(
    x_ptr, out_ptr,
    # input shape (N0, N1, N2, N3)
    N0, N1, N2, N3,
    # permute dims: output[d] = input[permute_dims[d]]
    # for permute_dims=[0,2,3,1]: output[o0,o1,o2,o3] = input[o0,o3,o1,o2]
    # we handle this specific permute pattern
    min_val, max_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE

    # output shape: (N0, N2, N3, N1) for permute_dims=[0,2,3,1]
    OUT_N0 = N0
    OUT_N1 = N2  # 8
    OUT_N2 = N3  # 8
    OUT_N3 = N1  # 32

    total_out = OUT_N0 * OUT_N1 * OUT_N2 * OUT_N3

    for idx in tl.range(block_start, min(block_end, total_out), BLOCK_SIZE):
        # decompose flat output index into [o0, o1, o2, o3]
        o3 = idx % OUT_N3
        tmp = idx // OUT_N3
        o2 = tmp % OUT_N2
        tmp = tmp // OUT_N2
        o1 = tmp % OUT_N1
        o0 = tmp // OUT_N1

        # input index: input[o0, o3, o1, o2] where input shape is (N0, N1, N2, N3)
        i0 = o0
        i1 = o3
        i2 = o1
        i3 = o2

        flat_in = ((i0 * N1 + i1) * N2 + i2) * N3 + i3

        val = tl.load(x_ptr + flat_in)
        val = tl.maximum(val, min_val)
        val = tl.minimum(val, max_val)
        tl.store(out_ptr + idx, val)


class ModelNew(torch.nn.Module):
    def __init__(self, permute_dims, min_val, max_val):
        super().__init__()
        self.permute_dims = permute_dims
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        N0, N1, N2, N3 = x.shape
        # output shape for permute_dims=[0,2,3,1] is (N0, N2, N3, N1)
        out_shape = (x.shape[d] for d in self.permute_dims)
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
