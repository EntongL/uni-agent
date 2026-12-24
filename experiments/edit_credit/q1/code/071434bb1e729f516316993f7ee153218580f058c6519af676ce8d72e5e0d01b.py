import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(in1, in2, out, half_dim: tl.constexpr, rows_per_grid):
    row = tl.program_id(0)
    num_rows = tl.num_programs(0)
    base_row = row // half_dim
    base_col = row % half_dim
    idx = tl.arange(0, half_dim)
    a = tl.load(in1 + base_row * half_dim + base_col + idx)
    b = tl.load(in2 + base_row * half_dim + base_col + idx)
    ca = tl.cumsum(a, 0)
    cb = tl.cumsum(b, 0)
    tl.store(out + base_row * half_dim * 2 + base_col * 2 + idx, ca)
    tl.store(out + base_row * half_dim * 2 + base_col * 2 + half_dim + idx, cb)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        out_shape = list(input1.shape)
        out_shape[self.dim] *= 2
        out = torch.empty(out_shape, device=input1.device, dtype=input1.dtype)
        half_dim = out_shape[-1] // 2
        rows = out_shape[0] * out_shape[1]
        _cumsum_cat_kernel[(rows,)](input1, input2, out, half_dim, rows)
        return out
