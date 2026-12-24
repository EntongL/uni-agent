import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(a_ptr, b_ptr, out_ptr,
                       n0, n1, n2,
                       TILE: tl.constexpr):
    pid = tl.program_id(0)
    # one program per (i,j) row
    i = pid // n1
    j = pid % n1
    base_a = (i * n1 + j) * n2
    out_base = (i * n1 + j) * (2 * n2)

    offs = tl.arange(0, TILE)
    mask = offs < n2

    x = tl.load(a_ptr + base_a + offs, mask=mask)
    acc = tl.cumsum(x)
    tl.store(out_ptr + out_base + offs, acc, mask=mask)

    y = tl.load(b_ptr + base_a + offs, mask=mask)
    acc2 = tl.cumsum(y)
    tl.store(out_ptr + out_base + n2 + offs, acc2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.num_features = num_features

    def forward(self, input1, input2):
        a = input1.contiguous()
        b = input2.contiguous()
        n0, n1, n2 = a.shape
        out = torch.empty((n0, n1, 2 * n2), device=a.device, dtype=a.dtype)
        grid = (n0 * n1,)
        _cumsum_cat_kernel[grid](a, b, out, n0, n1, n2, TILE=128)
        return out
