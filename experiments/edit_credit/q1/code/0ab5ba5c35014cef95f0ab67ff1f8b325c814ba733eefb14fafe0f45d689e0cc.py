import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(a_ptr, b_ptr, out_ptr,
                       n0, n1, n2,
                       TILE: tl.constexpr):
    pid = tl.program_id(0)
    # contiguous row (i,j) index
    row = pid // n2
    i = row // n1
    j = row % n1
    # a base = i*n1*n2 + j*n2
    base_a = (i * n1 + j) * n2
    base_b = base_a
    # out row base: i*n1*(2*n2) + j*(2*n2)
    out_base = (i * n1 + j) * (2 * n2)

    acc = tl.zeros((TILE,), dtype=a_ptr.dtype.element_ty)
    for k in tl.static_range(0, n2, TILE):
        offs = k + tl.arange(0, TILE)
        x = tl.load(a_ptr + base_a + offs)
        acc = tl.cumsum(x)
        tl.store(out_ptr + out_base + offs, acc)

    acc2 = tl.zeros((TILE,), dtype=b_ptr.dtype.element_ty)
    for k in tl.static_range(0, n2, TILE):
        offs = k + tl.arange(0, TILE)
        x = tl.load(b_ptr + base_b + offs)
        acc2 = tl.cumsum(x)
        tl.store(out_ptr + out_base + n2 + offs, acc2)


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
        grid = (n0 * n1 * n2,)
        _cumsum_cat_kernel[grid](a, b, out, n0, n1, n2, TILE=128)
        return out
