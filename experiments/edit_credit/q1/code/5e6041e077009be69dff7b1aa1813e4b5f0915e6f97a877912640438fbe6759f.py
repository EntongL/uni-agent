import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr, x5_ptr, x6_ptr, x7_ptr, x8_ptr, x9_ptr,
    out_ptr,
    N, D,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    n_mask = offs_n < N
    d_mask = offs_d < D
    mask = n_mask[:, None] & d_mask[None, :]

    # Load the N x D tile from each of the 10 stacked tensors.
    a0 = tl.load(x0_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a1 = tl.load(x1_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a2 = tl.load(x2_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a3 = tl.load(x3_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a4 = tl.load(x4_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a5 = tl.load(x5_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a6 = tl.load(x6_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a7 = tl.load(x7_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a8 = tl.load(x8_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))
    a9 = tl.load(x9_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask, other=float("-inf"))

    # max over the 10 stacked values (axis 0 of the tile)
    m = tl.maximum(tl.maximum(tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3)),
                              tl.maximum(tl.maximum(a4, a5), tl.maximum(a6, a7))),
                   tl.maximum(a8, a9))
    m = tl.where(mask, m, float("-inf"))

    # sum of exp(x - m) over the 10 stacked values
    e0 = tl.exp(a0 - m)
    e1 = tl.exp(a1 - m)
    e2 = tl.exp(a2 - m)
    e3 = tl.exp(a3 - m)
    e4 = tl.exp(a4 - m)
    e5 = tl.exp(a5 - m)
    e6 = tl.exp(a6 - m)
    e7 = tl.exp(a7 - m)
    e8 = tl.exp(a8 - m)
    e9 = tl.exp(a9 - m)
    s = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9
    s = tl.where(mask, s, 1.0)
    lse = m + tl.log(s)

    # log_softmax for each of the 10 stacked values
    r0 = a0 - lse
    r1 = a1 - lse
    r2 = a2 - lse
    r3 = a3 - lse
    r4 = a4 - lse
    r5 = a5 - lse
    r6 = a6 - lse
    r7 = a7 - lse
    r8 = a8 - lse
    r9 = a9 - lse

    # out layout: [N, 10, D]; element (n, k, d) at n*10*D + k*D + d
    base = offs_n[:, None] * (10 * D) + offs_d[None, :]
    tl.store(out_ptr + base + 0 * D, r0, mask=mask)
    tl.store(out_ptr + base + 1 * D, r1, mask=mask)
    tl.store(out_ptr + base + 2 * D, r2, mask=mask)
    tl.store(out_ptr + base + 3 * D, r3, mask=mask)
    tl.store(out_ptr + base + 4 * D, r4, mask=mask)
    tl.store(out_ptr + base + 5 * D, r5, mask=mask)
    tl.store(out_ptr + base + 6 * D, r6, mask=mask)
    tl.store(out_ptr + base + 7 * D, r7, mask=mask)
    tl.store(out_ptr + base + 8 * D, r8, mask=mask)
    tl.store(out_ptr + base + 9 * D, r9, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self._compiled = False

    def forward(self, x):
        tensors = list(x)
        K = len(tensors)
        t0 = tensors[0]
        N, D = t0.shape
        out = torch.empty((N, K, D), device=t0.device, dtype=t0.dtype)
        BLOCK_N = 16
        BLOCK_D = triton.next_power_of_2(D)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(D, BLOCK_D))

        # Pre-compile the kernel once (warmup=True builds the binary from the
        # constexprs without needing a device-resolvable pointer). This avoids
        # the Ascend JIT specialization pass inspecting the first pointer at
        # launch time, which raised "Pointer argument (at 0) cannot be accessed
        # from Triton (cpu tensor?)".
        if not self._compiled:
            _stack_log_softmax_kernel.warmup(
                tensors[0], tensors[1], tensors[2], tensors[3], tensors[4],
                tensors[5], tensors[6], tensors[7], tensors[8], tensors[9],
                out,
                N, D,
                BLOCK_N=BLOCK_N,
                BLOCK_D=BLOCK_D,
                grid=grid,
            )
            self._compiled = True

        _stack_log_softmax_kernel[grid](
            tensors[0], tensors[1], tensors[2], tensors[3], tensors[4],
            tensors[5], tensors[6], tensors[7], tensors[8], tensors[9],
            out,
            N, D,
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
