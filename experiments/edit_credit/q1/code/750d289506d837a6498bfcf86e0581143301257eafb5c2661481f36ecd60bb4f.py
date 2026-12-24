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
    is_dim0,
):
    # out[b, j] = -x[b, index[j]]  (dim=1)  or  out[j, b] = -x[index[j], b] (dim=0)
    pid = tl.program_id(0)
    b = pid // index_len
    j = pid % index_len
    col = tl.load(index_ptr + j)
    if is_dim0:
        # x [outer, 1], out [index_len, 1]
        val = tl.load(x_ptr + col)
        tl.store(out_ptr + j, -val)
    else:
        # x [outer, in_features], out [outer, index_len]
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
            outer = shape[0]
            in_features = 1
            grid = (index_len,)
        else:
            out_shape = shape[:dim] + [index_len] + shape[dim + 1:]
            outer = shape[0]
            in_features = shape[1]
            grid = (outer * index_len,)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        x2 = x.reshape(outer, in_features)
        out2 = out.reshape(index_len if dim == 0 else outer,
                           1 if dim == 0 else index_len)

        _index_select_neg_kernel[grid](
            x2, index, out2, outer, in_features, index_len, dim == 0
        )

        return out
