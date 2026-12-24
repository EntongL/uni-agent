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
    S1, S2, S3,
    O1, O2, O3,
    dim,
    BLOCK: tl.constexpr,
):
    nprog = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK
    total = 3 * N1 * N2 * N3
    for base in range(start, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        # Decompose flat output index into (k, i, j, l)
        k = offs // (N1 * N2 * N3)
        rem = offs % (N1 * N2 * N3)
        i = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        j = rem2 // N3
        l = rem2 % N3

        # Output index (insert stacked axis k at position dim)
        if dim == 0:
            oidx = k * O1 + i * O2 + j * O3 + l
        elif dim == 1:
            oidx = i * O1 + k * O2 + j * O3 + l
        else:
            oidx = i * O1 + j * O2 + k * O3 + l

        # Source index for each of the 3 tensors (drop the stacked axis k)
        if dim == 0:
            src_idx = i * S1 + j * S2 + l
        elif dim == 1:
            src_idx = i * S1 + l * S2
        else:
            src_idx = i * S1 + j * S2

        val = tl.where(k == 0, tl.load(x_ptr + src_idx, mask=mask),
                       tl.where(k == 1, tl.load(t1_ptr + src_idx, mask=mask),
                                tl.load(t2_ptr + src_idx, mask=mask)))
        val = val + 1.0
        tl.store(out_ptr + oidx, val, mask=mask)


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

        s_in = cont_strides(shape)
        s1 = cont_strides(self.tensor1.shape)
        s2 = cont_strides(self.tensor2.shape)
        s_out = cont_strides(out_shape)

        BLOCK = 256
        grid = (256,)
        _stack_add_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            N1, N2, N3,
            s_in[0], s_in[1], s_in[2],
            s_out[0], s_out[1], s_out[2],
            self.dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
