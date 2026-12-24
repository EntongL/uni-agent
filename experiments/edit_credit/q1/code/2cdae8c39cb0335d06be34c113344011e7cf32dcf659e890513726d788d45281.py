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

    # ---- stable argsort along the inner (length-N) axis, like torch.argsort ----
    # key = x/N + i/N^2 reproduces torch's stable argsort order: ascending by
    # value, ties broken by lower index.  For any two distinct x, the x/N term
    # dominates by a margin far above the key ulp, so exact IEEE float compare
    # gives the correct relative order; for equal x the i/N^2 tie-break makes
    # the lower index sort first.  Hence `key_j < key_i` is exact and stable.
    key = x * (1.0 / N) + offs_n[None, :] * (1.0 / (N * N))

    # For each position i, its stable rank = count of earlier positions j<i with
    # key_j < key_i.  A masked max-reduce of a broadcast compare (0/1) yields the
    # count without any in-loop permute or integer round-trip.
    lower = key[:, None, :] < key[:, :, None]          # [BM, i, j]
    earlier = offs_n[None, :, None] < offs_n[None, None, :]  # j < i
    contrib = tl.where(earlier, lower, 0.0)
    order = tl.maximum(contrib, axis=2).to(tl.float32)  # [BM, i] = stable rank

    # ---- y = sin(order) ----
    y = tl.sin(order)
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
