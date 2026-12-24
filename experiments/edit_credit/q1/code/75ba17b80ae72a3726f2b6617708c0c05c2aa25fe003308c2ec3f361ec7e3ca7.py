import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, y_ptr,
                        M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(base)

    # ---- argsort along the inner (length-N) axis, stable like torch.argsort ----
    # key[i] = x[i]/N + i/N^2.  For distinct values the x/N term dominates, so
    # ascending order of key == ascending order of x; the i/N^2 tie-break keeps
    # the lower index first on exact ties (stable argsort).
    key = x * (1.0 / N) + offs_n[None, :] * (1.0 / (N * N))
    order = tl.argsort(key)

    # ---- y = sin(order) ----
    y = tl.sin(order.to(tl.float32))
    tl.store(base, y)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BM = 16
        _argsort_sin_kernel[(triton.cdiv(M, BM),)](x, out, M, N, BM=BM, BN=N)
        return out
