import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_v2(
    x_ptr, index_ptr, out_ptr,
    row_len, n_idx,
    src_row_stride, dst_row_stride,
    sign,
    BLOCK: tl.constexpr,
):
    # 2-D tiling over (feature, selected-index). For every (f, i):
    #   out[f, i] = sign * x[f * src_row_stride + idx_i]
    #   dim=0: result[i, f] = -x[idx_i, f] -> src_row_stride=1,    dst_row_stride=n_idx
    #   dim=1: result[f, i] = -x[f, idx_i] -> src_row_stride=dim1, dst_row_stride=dim1
    pid_f = tl.program_id(0)
    pid_i = tl.program_id(1)

    idx = tl.load(index_ptr + pid_i)

    offs_f = pid_f * BLOCK + tl.arange(0, BLOCK)
    mask_f = offs_f < row_len

    src_off = offs_f * src_row_stride + idx
    dst_off = offs_f * dst_row_stride + pid_i

    vals = tl.load(x_ptr + src_off, mask=mask_f)
    tl.store(out_ptr + dst_off, sign * vals, mask=mask_f)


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
            out = torch.empty((n_idx, dim1), dtype=x.dtype, device=x.device)
            row_len = dim1
            src_row_stride = 1
            dst_row_stride = n_idx
        else:
            out = torch.empty((dim0, n_idx), dtype=x.dtype, device=x.device)
            row_len = dim0
            src_row_stride = dim1
            dst_row_stride = dim1

        if out.numel() == 0:
            return out

        BLOCK = 128
        grid = (triton.cdiv(row_len, BLOCK), n_idx)
        _index_select_neg_v2[grid](
            x, index, out,
            row_len, n_idx,
            src_row_stride, dst_row_stride,
            -1.0,
            BLOCK=BLOCK,
        )
        return out
