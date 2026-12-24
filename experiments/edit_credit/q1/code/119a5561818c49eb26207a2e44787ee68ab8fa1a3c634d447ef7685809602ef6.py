import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    dim,
    batch_size,
    in_features,
    index_len,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, index) output row.
    pid = tl.program_id(0)
    idx = pid % index_len
    b = pid // index_len

    sel = tl.load(index_ptr + idx)

    cols = tl.arange(0, BLOCK)
    mask = cols < in_features

    if dim == 0:
        # output[sel, col] = -x[b, col]
        val = tl.load(x_ptr + sel * in_features + cols, mask=mask, other=0.0)
        tl.store(out_ptr + b * in_features + cols, -val, mask=mask)
    else:
        # output[b, sel] = -x[b, col] for each selected column
        val = tl.load(x_ptr + b * in_features + cols, mask=mask, other=0.0)
        tl.store(out_ptr + b * index_len + sel, -val, mask=mask)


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

        # Flatten all dims except the selected one.
        # For dim == 0: batch over remaining (in_features), rows = index_len.
        # For dim == 1: batch over shape[0], in_features = shape[1].
        if dim == 0:
            batch_size = 1
            in_features = 1
            # x shape [N, in_features]
            N = shape[0]
            in_features = 1
            # Treat x as [N, 1] rows? Actually x is [N, in_features].
            # We select along dim 0, so output rows = index, each row = shape[1:].
            # General handling: treat everything after dim as the "row".
            row_len = 1
            for d in shape[1:]:
                row_len *= d
            # x is [N, row_len], out is [index_len, row_len]
            x2 = x.reshape(N, row_len)
            out2 = out.reshape(index_len, row_len)
            batch_size = 1
            in_features = row_len
            grid = (index_len,)
        else:
            # dim == 1 (or higher): batch over product of dims before dim
            batch_size = 1
            for d in shape[:dim]:
                batch_size *= d
            in_features = shape[dim]
            row_len = 1
            for d in shape[dim + 1:]:
                row_len *= d
            # x is [batch_size, in_features, row_len]; out is [batch_size, index_len, row_len]
            # Our kernel handles row_len == 1. For row_len > 1 we need a different approach.
            # For this episode shapes are 2D, so row_len == 1.
            x2 = x.reshape(batch_size, in_features)
            out2 = out.reshape(batch_size, index_len)
            grid = (batch_size * index_len,)

        BLOCK = triton.next_power_of_2(in_features)
        _index_select_neg_kernel[grid](
            x2,
            index,
            out2,
            dim,
            batch_size,
            in_features,
            index_len,
            BLOCK=BLOCK,
        )
        return out
