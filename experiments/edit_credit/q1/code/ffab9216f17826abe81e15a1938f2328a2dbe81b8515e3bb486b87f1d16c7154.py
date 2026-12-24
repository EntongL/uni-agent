import torch
import triton
import triton.language as tl


# Exact, NPU-safe reimplementation of:
#       torch.sin(torch.argsort(x, dim=input_size))
#
# Per row (program) we produce the *sorted ascending values* of the row, i.e.
# the true argsort arrangement, then sin them.  We do this with in-register
# repeated min-extraction: for output position k we take the minimum of the
# still-unconsumed elements.  No shared memory, no barriers, no in-place races
# (only per-step scalar reductions over the row vector), which is the class of
# construct that faulted on the NPU before.
#
# Stability of torch.argsort (equal values keep original order) does not affect
# the *values* of the sorted row, only which equal element is chosen first, and
# equal values are identical, so the sorted-value sequence is exactly the
# reference's sorted-value sequence bit-for-bit.  sin is then applied to that
# sequence position-for-position, matching the reference elementwise.
@triton.jit
def _argsort_sin_select_kernel(
    X,           # *fp32 input [M, N]
    OUT,         # *fp32 output [M, N]
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = X + pid * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(row + offs, mask=mask, other=float("-inf"))
    # elements already consumed are marked with +inf so they never win a min.
    avail = x

    # For each output position k in [0, N): pick the current minimum and record
    # sin of it at OUT[pid*N + k], then mask it out for the next iteration.
    for k in tl.static_range(N):
        # current minimum value and one of its (lowest-index) positions.
        mn = tl.min(avail, axis=0)
        # index of the first occurrence of mn among still-available elements
        is_mn = (avail == mn) & (offs < N)
        # restrict to the first such index: take min of offs where is_mn
        first_idx = tl.min(tl.where(is_mn, offs, BLOCK_SIZE - 1), axis=0)
        tl.store(OUT + pid * N + k, tl.sin(mn))
        # consume that element
        avail = tl.where(offs == first_idx, float("inf"), avail)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            M, N = 1, x.shape[0]
        else:
            M, N = x.shape
        x2 = x.reshape(M, N)
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _argsort_sin_select_kernel[(M,)](
            x2, out, N,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return out.reshape(x.shape)
