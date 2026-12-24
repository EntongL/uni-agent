import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    N1, N2, N3,
    O1, O2, O3,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = N1 * N2 * N3

    # Decompose the base-shape tile index into (i, j, l)
    i = pid // (N2 * N3)
    rem = pid % (N2 * N3)
    j = rem // N3
    l = rem % N3

    # Base source index (same for x, t1, t2; they share the base shape)
    src = i * (N2 * N3) + j * N3 + l

    # Output offset contributed by the base coords, depends on DIM
    if DIM == 0:
        obase = i * O2 + j * O3 + l
    elif DIM == 1:
        obase = i * O1 + j * O3 + l
    else:
        obase = i * O1 + j * O2 + l

    # Stride of the stacked axis k in the output
    if DIM == 0:
        ok = O1
    elif DIM == 1:
        ok = O2
    else:
        ok = O3

    o = out_ptr + obase
    xv = tl.load(x_ptr + src) + 1.0
    v1 = tl.load(t1_ptr + src) + 1.0
    v2 = tl.load(t2_ptr + src) + 1.0
    tl.store(o, xv)
    tl.store(o + ok, v1)
    tl.store(o + 2 * ok, v2)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        shape = x.shape
        N1, N2, N3 = shape[0], shape[1], shape[2]
        out_shape = list(shape)
        out_shape.insert(self.dim, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        def cont_strides(shp):
            strides = [1] * len(shp)
            for d in range(len(shp) - 2, -1, -1):
                strides[d] = strides[d + 1] * shp[d + 1]
            return strides

        s_out = cont_strides(out_shape)

        BLOCK = 128
        grid = (N1 * N2 * N3,)
        _stack_add_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            N1, N2, N3,
            s_out[0], s_out[1], s_out[2],
            DIM=self.dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
