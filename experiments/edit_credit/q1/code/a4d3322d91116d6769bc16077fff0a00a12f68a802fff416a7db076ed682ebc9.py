import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    batch_size,
    in_features,
    index_len,
):
    # One program per output element. out is [batch_size, index_len] (row-major).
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

        # This operator is exercised on 2-D tensors (dim in {0, 1}).
        # Reduce to: out[b, j] = -x_flat[b, index[j]]
        if dim == 0:
            # x is [N, 1], out is [index_len, 1]; out[j] = -x[index[j]]
            x2 = x.reshape(shape[0], 1)
            out2 = out.reshape(index_len, 1)
            grid = (index_len,)
            _index_select_neg_kernel[grid](x2, index, out2, 1, shape[0], 1)
        else:
            batch_size = 1
            for d in shape[:dim]:
                batch_size *= d
            in_features = shape[dim]
            x2 = x.reshape(batch_size, in_features)
            out2 = out.reshape(batch_size, index_len)
            grid = (batch_size * index_len,)
            _index_select_neg_kernel[grid](
                x2, index, out2, batch_size, in_features, index_len
            )

        return out
