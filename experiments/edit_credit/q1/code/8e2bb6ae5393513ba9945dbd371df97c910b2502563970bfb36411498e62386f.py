import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr, idx_ptr, out_ptr,
    dim,
    n_outer, n_inner, n_sel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    outer = pid // n_sel
    sel = pid % n_sel

    sel_idx = tl.load(idx_ptr + sel)

    # source row: x[outer, sel_idx, :]; dest row: out[outer, sel, :]
    src_base = x_ptr + (outer * n_inner) + (sel_idx.to(tl.int64) * n_inner)
    dst_base = out_ptr + (outer * n_inner) + (sel.to(tl.int64) * n_inner)

    offs = tl.arange(0, BLOCK)
    mask = offs < n_inner
    vals = tl.load(src_base + offs, mask=mask, other=0.0)
    vals = -vals
    tl.store(dst_base + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        shape = x.shape
        dim = dim % x.dim()
        n_sel = index.shape[0]

        n_outer = 1
        for i in range(dim):
            n_outer *= shape[i]
        n_inner = 1
        for i in range(dim + 1, x.dim()):
            n_inner *= shape[i]

        out = torch.empty(n_outer * n_sel * n_inner, dtype=x.dtype, device=x.device)

        grid = (n_outer * n_sel,)
        BLOCK = triton.next_power_of_2(n_inner)
        _index_select_neg_kernel[grid](
            x, index, out,
            dim,
            n_outer, n_inner, n_sel,
            BLOCK=BLOCK,
        )

        # index_select inserts the selected index as a NEW dimension:
        # out[i0..i_{dim-1}, s, i_{dim}..i_{d-1}] = x[i0..i_{dim-1}, idx[s], i_{dim}..]
        out_shape = list(shape[:dim]) + [n_sel] + list(shape[dim:])
        result = out.reshape(out_shape)
        return [result]
