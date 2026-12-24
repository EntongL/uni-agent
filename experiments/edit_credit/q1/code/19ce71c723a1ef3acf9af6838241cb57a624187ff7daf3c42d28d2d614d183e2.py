import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    x_stride0,
    x_stride1,
    out_stride0,
    out_stride1,
    M,           # size of the NON-selected dim (vector length)
    I,           # number of selected indices (rows to loop over)
    dim,
    BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over the selected-dim positions.
    nprog = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for row in range(pid0, I, nprog):
        idx = tl.load(index_ptr + row)
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        if dim == 0:
            # output[row, m] = -x[index[row], m]
            vals = tl.load(x_ptr + idx * x_stride0 + offs * x_stride1, mask=mask)
            tl.store(out_ptr + row * out_stride0 + offs * out_stride1, -vals, mask=mask)
        else:
            # output[m, row] = -x[m, index[row]]
            vals = tl.load(x_ptr + offs * x_stride0 + idx * x_stride1, mask=mask)
            tl.store(out_ptr + offs * out_stride0 + row * out_stride1, -vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        dim = int(dim)
        x = x.contiguous()
        index = index.contiguous()
        M, K = x.shape[0], x.shape[1]
        I = index.numel()

        if dim == 0:
            out = torch.empty((I, K), dtype=x.dtype, device=x.device)
            block = triton.next_power_of_2(K)
        else:
            out = torch.empty((M, I), dtype=x.dtype, device=x.device)
            block = triton.next_power_of_2(M)

        _index_select_neg_kernel[(256,)](
            x, index, out,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            M, I, dim,
            BLOCK=block,
        )
        return out
