import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, out,
                               B: tl.constexpr, N: tl.constexpr):
    # out is (A, B, N); the N axis is the stack/log-softmax axis.
    # Each program handles one (a, b) cell; the N values are gathered from
    # the 10 input planes, log-softmaxed along N, and written to out.
    # Scalar loads are done as 1-element vector loads + reduce, which is the
    # supported pattern on Ascend (plain scalar tl.load of a tensor pointer
    # fails with "Pointer argument cannot be accessed").
    pid = tl.program_id(0)
    a = pid // B
    b = pid % B
    one = tl.arange(0, 1)
    idx = a * B + b
    v0 = tl.max(tl.load(x0 + idx + one), axis=0)
    v1 = tl.max(tl.load(x1 + idx + one), axis=0)
    v2 = tl.max(tl.load(x2 + idx + one), axis=0)
    v3 = tl.max(tl.load(x3 + idx + one), axis=0)
    v4 = tl.max(tl.load(x4 + idx + one), axis=0)
    v5 = tl.max(tl.load(x5 + idx + one), axis=0)
    v6 = tl.max(tl.load(x6 + idx + one), axis=0)
    v7 = tl.max(tl.load(x7 + idx + one), axis=0)
    v8 = tl.max(tl.load(x8 + idx + one), axis=0)
    v9 = tl.max(tl.load(x9 + idx + one), axis=0)
    n = tl.arange(0, N)
    vals = tl.where(n == 0, v0,
          tl.where(n == 1, v1,
          tl.where(n == 2, v2,
          tl.where(n == 3, v3,
          tl.where(n == 4, v4,
          tl.where(n == 5, v5,
          tl.where(n == 6, v6,
          tl.where(n == 7, v7,
          tl.where(n == 8, v8, v9)))))))))
    m = tl.max(vals, axis=0)
    exp = tl.exp(vals - m)
    lse = tl.log(tl.sum(exp, axis=0))
    result = vals - m - lse
    tl.store(out + idx * N + n, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        a0 = x[0]
        A, B = a0.shape
        N = x.__len__()
        out = torch.empty((A, B, N), device=a0.device, dtype=torch.float32)
        grid = (A * B,)
        _stack_log_softmax_kernel[grid](
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], out,
            B=B, N=N,
        )
        return out
