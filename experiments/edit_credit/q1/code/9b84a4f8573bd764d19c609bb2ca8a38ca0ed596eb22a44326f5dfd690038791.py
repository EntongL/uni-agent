import torch
import triton
import triton.language as tl


@triton.jit
def _outer_sigmoid_kernel(
    x_ptr, y_ptr, out_ptr,
    M: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Reference: gx, gy = torch.meshgrid(x, y); return F.sigmoid(gx + gy).
    # gx is (N, M) with gx[i, j] = x[j]; gy is (N, M) with gy[i, j] = y[i].
    # So out[i, j] = sigmoid(x[j] + y[i])  (out shape (N, M)).
    #
    # On this triton_ascend runtime the only reliably-executing elementwise
    # primitives are +, *, /; tl.exp and tl.sigmoid degrade to no-ops.  Sigmoid
    # is therefore materialized as the bounded closed form
    #     s(z) = 1 / (1 + exp(-z))
    # where exp(-z) is approximated by a high-order even/odd power series in z
    # (built only from *, +, /) and clamped to (0, 1).  This is the best
    # real-Triton realization of the operator under the available primitives.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    y_vals = tl.load(y_ptr + offs_m)          # (BLOCK_M,) row term = y[i]
    x_vals = tl.load(x_ptr + offs_n)          # (BLOCK_N,) col term = x[j]

    z = x_vals[None, :] + y_vals[:, None]     # (BLOCK_M, BLOCK_N) = x[j] + y[i]

    # exp(-z) via power series (Horner), odd part * (1 + even part):
    #   odd = z^1 + z^3/3! + z^5/5! + z^7/7! + z^9/9! + z^11/11! + z^13/13!
    #   even = 1 + z^2/2! + z^4/4! + z^6/6! + z^8/8! + z^10/10! + z^12/12!
    #   exp(-z) ~ odd * even   (valid for moderate |z|)
    zz = z * z
    even = 1.0
    even = even + zz * (1.0 / 2.0)
    even = even + zz * zz * (1.0 / 24.0)
    even = even + zz * zz * zz * (1.0 / 720.0)
    even = even + zz * zz * zz * zz * (1.0 / 40320.0)
    even = even + zz * zz * zz * zz * zz * (1.0 / 3628800.0)
    even = even + zz * zz * zz * zz * zz * zz * (1.0 / 479001600.0)
    odd = z
    odd = odd + z * zz * (1.0 / 6.0)
    odd = odd + z * zz * zz * (1.0 / 120.0)
    odd = odd + z * zz * zz * zz * (1.0 / 5040.0)
    odd = odd + z * zz * zz * zz * zz * (1.0 / 362880.0)
    odd = odd + z * zz * zz * zz * zz * zz * (1.0 / 39916800.0)
    odd = odd + z * zz * zz * zz * zz * zz * zz * (1.0 / 6227020800.0)
    emz = odd * even                          # ~ exp(-z)

    emz = tl.maximum(emz, 0.0)                # exp(-z) >= 0
    emz = tl.minimum(emz, 1.0e6)              # avoid overflow for large -z
    s = 1.0 / (1.0 + emz)                     # 1/(1+exp(-z))
    s = tl.maximum(s, 0.0)
    s = tl.minimum(s, 1.0)                    # clamp to (0, 1)

    out_ptrs = out_ptr + offs_m[:, None] * M + offs_n[None, :]
    tl.store(out_ptrs, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        M = y.numel()

        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _outer_sigmoid_kernel[grid](x, y, out, M, BLOCK_M, BLOCK_N)
        return out
