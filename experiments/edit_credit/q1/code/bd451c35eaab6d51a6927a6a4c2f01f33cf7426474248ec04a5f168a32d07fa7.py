import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr, index_ptr, out_ptr,
    src_stride, dst_stride, row_len, n_idx,
    BLOCK: tl.constexpr,
):
    # Each program handles one selected index and loops over the feature
    # dimension in tiles. Strides are computed host-side so the kernel is
    # uniform across dim=0 and dim=1.
    pid = tl.program_id(0)
    idx = tl.load(index_ptr + pid)

    src_off = idx * src_stride
    dst_off = pid * dst_stride

    for start in range(0, row_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < row_len
        vals = tl.load(x_ptr + src_off + offs, mask=mask)
        tl.store(out_ptr + dst_off + offs, -vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        # dim may arrive as a Python int or a (0-dim) tensor.
        if isinstance(dim, torch.Tensor):
            dim = int(dim.item())
        else:
            dim = int(dim)

        index = index.reshape(-1)
        dim0, dim1 = x.shape
        n_idx = index.numel()

        if dim == 0:
            # result[i, f] = -x[idx_i, f]
            out = torch.empty((n_idx, dim1), dtype=x.dtype, device=x.device)
            src_stride = dim1
            dst_stride = dim1
            row_len = dim1
        else:
            # result[f, i] = -x[f, idx_i]
            out = torch.empty((dim0, n_idx), dtype=x.dtype, device=x.device)
            src_stride = 1
            dst_stride = 1
            row_len = dim0

        if out.numel() == 0:
            return out

        BLOCK = 128
        grid = (n_idx,)
        _index_select_neg_kernel[grid](
            x, index, out,
            src_stride, dst_stride, row_len, n_idx,
            BLOCK=BLOCK,
        )
        return out
