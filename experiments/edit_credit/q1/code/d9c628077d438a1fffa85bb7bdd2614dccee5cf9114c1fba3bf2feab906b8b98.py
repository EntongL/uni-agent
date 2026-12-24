import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(in1, in2, out, rows_per_row: tl.constexpr, half_dim: tl.constexpr):
    row = tl.program_id(0)
    base = row * half_dim
    idx = tl.arange(0, half_dim)
    a = tl.load(in1 + base + idx)
    b = tl.load(in2 + base + idx)
    ca = tl.cumsum(a, 0)
    cb = tl.cumsum(b, 0)
    tl.store(out + row * half_dim * 2 + idx, ca)
    tl.store(out + row * half_dim * 2 + half_dim + idx, cb)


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
        _cumsum_cat_kernel[(rows,)](input1, input2, out, out_shape[1], half_dim)
        return out
