import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr, index_ptr, out_ptr,
    row_len, n_idx,
    src_row_stride, dst_row_stride,
    BLOCK: tl.constexpr,
):
    # Each program handles one (feature, selected-index) tile.
    #   dim=0: result[i, f] = -x[idx_i, f]  ->  src_row_stride = 1, dst_row_stride = n_idx
    #   dim=1: result[f, i] = -x[f, idx_i]  ->  src_row_stride = dim1, dst_row_stride = dim1
    # Both are covered by: out[f, i] = -x[f * src_row_stride + idx_i * src_idx_stride]
    # with src_idx_stride folded into src_row_stride handling below.
    pid_f = tl.program_id(0)
    pid_i = tl.program_id(1)

    idx = tl.load(index_ptr + pid_i)

    offs_f = pid_f * BLOCK + tl.arange(0, BLOCK)
    mask_f = offs_f < row_len

    # source row base = feature * src_row_stride; column offset = idx
    src_off = offs_f * src_row_stride + idx
    dst_off = offs_f * dst_row_stride + pid_i

    vals = tl.load(x_ptr + src_off, mask=mask_f)
    tl.store(out_ptr + dst_off, -vals, mask=mask_f)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        if isinstance(dim, torch.Tensor):
            dim = int(dim.item())
        else:
            dim = int(dim)

        index = index.reshape(-1)
        dim0, dim1 = x.shape
        n_idx = index.numel()

        if dim == 0:
            # result[i, f] = -x[idx_i, f]; iterate feature-major, index columns
            out = torch.empty((n_idx, dim1), dtype=x.dtype, device=x.device)
            row_len = dim1          # contiguous feature extent per row
            src_row_stride = 1      # moving one feature = +1 in x
            dst_row_stride = n_idx  # out[i, f] -> i * n_idx + f
        else:
            # result[f, i] = -x[f, idx_i]
            out = torch.empty((dim0, n_idx), dtype=x.dtype, device=x.device)
            row_len = dim0          # iterate over the feature (row) dimension
            src_row_stride = dim1   # moving one feature = +dim1 in x
            dst_row_stride = dim1   # out[f, i] -> f * dim1 + i

        if out.numel() == 0:
            return out

        BLOCK = 128
        grid = (triton.cdiv(row_len, BLOCK), n_idx)
        _index_select_neg_kernel[grid](
            x, index, out,
            row_len, n_idx,
            src_row_stride, dst_row_stride,
            BLOCK=BLOCK,
        )
        return out
