import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row_kernel(X, OUT, R: tl.constexpr, C: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, C)
    x = tl.load(X + pid * R + offs)

    # rank(x[j]) = #{i != j : x[i] < x[j]} + #{i < j : x[i] == x[j]}  (stable ascending)
    less = (x[None, :] < x[:, None]).to(tl.int32)
    eq = (x[None, :] == x[:, None]).to(tl.int32)
    rank = tl.sum(less, axis=1) + tl.cumsum(eq, axis=1) - 1

    tl.store(OUT + pid * R + offs, tl.sin(rank.to(tl.float32)))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        R, C = x.shape
        out = torch.empty_like(x)
        K = triton.next_power_of_2(C)
        _argsort_sin_row_kernel[(R,)](x, out, R=R, C=K, K=K)
        return out
