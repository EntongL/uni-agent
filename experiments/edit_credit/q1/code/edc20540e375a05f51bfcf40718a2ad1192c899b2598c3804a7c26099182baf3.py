import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row_kernel(X, OUT, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, C)
    x = tl.load(X + pid * R + offs)

    # argsort permutation via flip+ascending cumulative-max (stable, matches torch.argsort)
    y = tl.flip(x, 0)
    y = tl.cumsum(tl.flip(tl.cumsum(y, 0), 0), 0)  # ascending cumulative max
    y = tl.flip(y, 0)                              # descending cumulative max
    order = tl.flip(tl.cumsum(y, 0), 0)            # ascending cumulative sum == rank+1
    perm = order - 1                               # ascending argsort indices (0-based)

    tl.store(OUT + pid * R + offs, tl.sin(perm.to(tl.float32)))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        R, C = x.shape
        out = torch.empty_like(x)
        K = triton.next_power_of_2(C)
        _argsort_sin_row_kernel[(R,)](x, out, R=R, C=K)
        return out
