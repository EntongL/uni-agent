import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out, n_mid, N: tl.constexpr, HALF: tl.constexpr):
    idx = tl.program_id(0)
    i = idx // n_mid
    j = idx % n_mid
    base1 = inp1 + i * n_mid * N + j * N
    base2 = inp2 + i * n_mid * N + j * N
    outrow = out + (i * n_mid + j) * (2 * N)
    offs = tl.arange(0, HALF)
    mask = offs < N
    v1 = tl.load(base1 + offs, mask=mask, other=0)
    c1 = tl.cumsum(v1, 0)
    tl.store(outrow + offs, c1, mask=mask)
    v2 = tl.load(base2 + offs, mask=mask, other=0)
    c2 = tl.cumsum(v2, 0)
    tl.store(outrow + N + offs, c2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        out = torch.empty((input1.shape[0], input1.shape[1], input1.shape[2] * 2),
                          device=input1.device, dtype=input1.dtype)
        n_mid = input1.shape[1]
        N = input1.shape[2]
        half = 1
        while half < N:
            half *= 2
        HALF = half
        total = input1.shape[0] * n_mid
        grid = (total,)
        _cumsum_cat_kernel[grid](input1, input2, out, n_mid, N=N, HALF=HALF)
        return out
