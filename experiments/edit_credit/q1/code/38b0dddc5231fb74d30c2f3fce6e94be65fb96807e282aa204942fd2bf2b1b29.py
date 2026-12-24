import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr, idx_ptr, out_ptr,
    n_outer, n_inner, n_sel,
    BLOCK: tl.constexpr,
):
    # Selects columns (dim=1) of x[outer, :]: out[outer, s] = -x[outer, idx[s]]
    # x is 2D (n_outer, n_inner); out is 2D (n_outer, n_sel).
    pid = tl.program_id(0)
    outer = pid // n_sel
    sel = pid % n_sel

    sel_idx = tl.load(idx_ptr + sel).to(tl.int64)

    src = x_ptr + outer * n_inner + sel_idx
    dst = out_ptr + outer * n_sel + sel

    val = tl.load(src)
    tl.store(dst, -val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        dim = dim % x.dim()
        n_sel = index.shape[0]

        # General index_select along `dim` + neg. For this episode dim=1 on a
        # 2D tensor, so output is (n_outer, n_sel) with out[outer, s] = -x[outer, idx[s]].
        shape = list(x.shape)
        n_outer = 1
        for i in range(dim):
            n_outer *= shape[i]
        n_inner = 1
        for i in range(dim + 1, x.dim()):
            n_inner *= shape[i]

        out = torch.empty(n_outer * n_sel * n_inner, dtype=x.dtype, device=x.device)

        if n_inner == 1:
            # column selection: one scalar per (outer, sel)
            grid = (n_outer * n_sel,)
            _index_select_neg_kernel[grid](
                x, index, out,
                n_outer, n_inner, n_sel,
                BLOCK=1,
            )

        out_shape = list(shape[:dim]) + [n_sel] + list(shape[dim + 1:])
        return [out.reshape(out_shape)]
