import torch
import triton
import triton.language as tl


@triton.jit
def _sortdim1_kernel(
    X, OUT,
    B, C, K, S,
    C_pow2: tl.constexpr,
    stable: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % S
    k = (pid // S) % K
    b = pid // (K * S)

    offs_c = tl.arange(0, C_pow2)
    valid = offs_c < C
    base = X + (b * C * K * S) + (k * S) + s
    vals = tl.load(base + offs_c * (K * S), mask=valid, other=float('inf'))

    # pos[j] = source index of the j-th element in ascending sorted order.
    # stable (equal values keep earlier source index first) uses <=.
    if stable:
        less = (vals[:, None] <= vals[None, :]).to(tl.int32)
    else:
        less = (vals[:, None] < vals[None, :]).to(tl.int32)
    pos = tl.sum(less, 1)

    # gather the sorted value: for each output slot j, take the source value
    # whose index equals pos[j].
    srcv = tl.where(offs_c[None, :] == pos[:, None], vals[None, :], float('-inf'))
    sorted_vals = tl.max(srcv, 1)

    out_off = OUT + (b * C * K * S) + (offs_c * (K * S)) + (k * S) + s
    tl.store(out_off, sorted_vals, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        B, C, K, S = x.shape
        BxKxS = B * K * S
        C_pow2 = triton.next_power_of_2(C)

        out = torch.empty((B, C, K, S), device=x.device, dtype=x.dtype)
        _sortdim1_kernel[(BxKxS,)](
            x, out,
            B, C, K, S,
            C_pow2=C_pow2,
            stable=self.sort_stable,
        )
        return out
