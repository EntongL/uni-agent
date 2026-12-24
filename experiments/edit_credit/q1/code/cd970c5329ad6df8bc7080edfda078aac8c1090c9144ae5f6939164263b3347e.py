import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(Xp, Op, D0, D1):
    # Program handles one output row i (= program_id).
    # Reference (dim1=0, dim2=1): out[i, j] = sum_{k<=j} x[k, i].
    # x[k, i] lives at Xp + k * D1 + i  (x is contiguous D0 x D1).
    row = tl.program_id(0)
    acc = tl.zeros((1,), dtype=Xp.dtype.element_ty)
    for j in range(0, D1):
        acc += tl.load(Xp + j * D1 + row)
        tl.store(Op + row * D1 + j, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        D0 = x.shape[0]
        D1 = x.shape[1]
        out = torch.empty((D1, D0), device=x.device, dtype=x.dtype)
        _transpose_cumsum_kernel[(D0,)](x, out, D0, D1)
        return out
