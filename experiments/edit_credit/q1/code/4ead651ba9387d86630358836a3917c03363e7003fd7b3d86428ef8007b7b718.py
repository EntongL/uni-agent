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
    M,
    K,
    I,
    dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if dim == 0:
        # output[i, k] = -x[index[i], k]
        idx = tl.load(index_ptr + pid)
        offs = tl.arange(0, BLOCK)
        mask = offs < K
        vals = tl.load(x_ptr + idx * x_stride0 + offs * x_stride1, mask=mask)
        tl.store(out_ptr + pid * out_stride0 + offs * out_stride1, -vals, mask=mask)
    else:
        # output[m, i] = -x[m, index[i]]
        idx = tl.load(index_ptr + pid)
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        vals = tl.load(x_ptr + offs * x_stride0 + idx * x_stride1, mask=mask)
        tl.store(out_ptr + offs * out_stride0 + pid * out_stride1, -vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        dim = int(dim)
        x = x.contiguous()
        shape = list(x.shape)
        index = index.contiguous()
        idx_shape = list(index.shape)
        out_shape = shape[:dim] + idx_shape + shape[dim + 1:]

        if dim == 0:
            M = shape[0]
            K = shape[1]
            I = index.numel()
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            block = triton.next_power_of_2(max(K, 1))
            _index_select_neg_kernel[(I,)](
                x, index, out,
                x.stride(0), x.stride(1),
                out.stride(0), out.stride(1),
                M, K, I, dim,
                BLOCK=block,
            )
        else:
            M = shape[0]
            K = shape[1]
            I = index.numel()
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            block = triton.next_power_of_2(max(M, 1))
            _index_select_neg_kernel[(I,)](
                x, index, out,
                x.stride(0), x.stride(1),
                out.stride(0), out.stride(1),
                M, K, I, dim,
                BLOCK=block,
            )
        return out
