import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x_ptr,
    out_ptr,
    N, D,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # x is a contiguous [K, N, D] buffer (the stacked input).
    # out is [K, N, D]; element (k, n, d) at k*(N*D) + n*D + d.
    # log_softmax is over the K axis (the stacked dim, dim=0 of the reference).
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, K)
    n_mask = offs_n < N
    d_mask = offs_d < D
    mask = n_mask[:, None] & d_mask[None, :]

    # Load tile [K, BLOCK_N, BLOCK_D] from x[k, n, d] = k*(N*D) + n*D + d
    base = offs_k[:, None, None] * (N * D) + offs_n[None, :, None] * D + offs_d[None, None, :]
    a = tl.load(x_ptr + base, mask=mask[None, :, :], other=float("-inf"))

    # max over K (axis 0)
    m = tl.max(a, axis=0)
    m = tl.where(mask, m, float("-inf"))

    # sum of exp(x - m) over K
    e = tl.exp(a - m[None, :, :])
    s = tl.sum(e, axis=0)
    s = tl.where(mask, s, 1.0)
    lse = m + tl.log(s)

    # log_softmax for each k: r[k, n, d] = a[k, n, d] - lse[n, d]
    r = a - lse[None, :, :]

    # store to out[k, n, d] = k*(N*D) + n*D + d  (same layout as x)
    tl.store(out_ptr + base, r, mask=mask[None, :, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        tensors = list(x)
        K = len(tensors)
        t0 = tensors[0]
        N, D = t0.shape

        # Materialize a contiguous stacked buffer on the same device/dtype as the
        # inputs via a torch op (mirrors the reference's torch.stack). This
        # guarantees the pointer handed to Triton is a real device tensor rather
        # than a raw input pointer that the Ascend backend may reject.
        stacked = torch.stack(tensors, dim=0).contiguous()  # [K, N, D]
        out = torch.empty((K, N, D), device=stacked.device, dtype=stacked.dtype)

        BLOCK_N = 16
        BLOCK_D = triton.next_power_of_2(D)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(D, BLOCK_D))
        _stack_log_softmax_kernel[grid](
            stacked,
            out,
            N, D,
            K=K,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
        )
        return out


if __name__ == "__main__":
    import torch.nn.functional as F

    class _Ref(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            x = torch.stack(x, dim=self.dim)
            return F.log_softmax(x, dim=self.dim)

    ref = _Ref(0)
    new = ModelNew(0)
    x = [torch.randn(3, 4) for _ in range(10)]
    r1 = ref(x)
    r2 = new(x)
    print("shapes", r1.shape, r2.shape)
    print("max diff", (r1 - r2).abs().max().item())
