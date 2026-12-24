import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    outer,
    in_features,
    index_len,
):
    # out is [outer, index_len] (row-major); x is [outer, in_features].
    # out[b, j] = -x[b, index[j]]  (dim=1)  or  out[j, b] = -x[index[j], b] (dim=0)
    pid = tl.program_id(0)
    b = pid // index_len
    j = pid % index_len
    col = tl.load(index_ptr + j)
    val = tl.load(x_ptr + b * in_features + col)
    tl.store(out_ptr + b * index_len + j, -val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        if isinstance(dim, torch.Tensor):
            dim = int(dim.item())
        dim = int(dim)

        shape = list(x.shape)
        index = index.reshape(-1)
        index_len = index.shape[0]

        if dim == 0:
            out_shape = [index_len] + shape[1:]
        else:
            out_shape = shape[:dim] + [index_len] + shape[dim + 1:]

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Collapse leading dims into a single outer dim and launch the kernel once.
        # dim=1: x [outer, in_features], out [outer, index_len]
        # dim=0: x [in_features=outer, tail=1], out [index_len, 1]
        if dim == 0:
            outer = shape[0]
            x2 = x.reshape(outer, 1)
            out2 = out.reshape(index_len, 1).t().contiguous()
            grid = (index_len,)
            _index_select_neg_kernel[grid](x2, index, out2, 1, outer, 1)
        else:
            outer = shape[0]
            in_features = shape[1]
            x2 = x.reshape(outer, in_features)
            out2 = out.reshape(outer, index_len)
            grid = (outer * index_len,)
            _index_select_neg_kernel[grid](x2, index, out2, outer, in_features, index_len)

        return out
