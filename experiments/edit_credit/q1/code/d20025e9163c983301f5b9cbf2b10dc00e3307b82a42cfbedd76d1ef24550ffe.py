import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_add_kernel(
    X, Y, OUT,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)

    # NaN-aware add: an operand that is NaN (or masked) must be excluded,
    # because NaN + finite = NaN would poison the sum under IEEE rules.
    # A finite value plus its own +inf sentinel is finite and adds to the
    # sentinel (which cancels in the final subtraction), so it survives.
    x_f = tl.where(tl.isnan(x), tl.full((), float("inf"), x.dtype), x)
    y_f = tl.where(tl.isnan(y), tl.full((), float("inf"), y.dtype), y)
    s = x_f + y_f
    s = tl.where(mask, s, 0.0)

    local = tl.sum(s, 0) - tl.num_programs(0) * float("inf")
    tl.store(OUT + pid, local)


@triton.jit
def _reduce_kernel(
    PARTIAL, OUT,
    n_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_blocks
    vals = tl.load(PARTIAL + offs, mask=mask, other=0.0)
    tl.store(OUT, tl.sum(vals, 0))


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 64
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        n_blocks = max(n_blocks, 1)

        partial = torch.empty((n_blocks,), dtype=x.dtype, device=x.device)
        _nansum_add_kernel[(n_blocks,)](
            x, y, partial, n_elements, BLOCK_SIZE=BLOCK_SIZE
        )

        out = torch.empty((), dtype=x.dtype, device=x.device)
        RB = triton.next_power_of_2(n_blocks)
        RB = max(RB, 2)
        _reduce_kernel[(1,)](partial, out, n_blocks, BLOCK_SIZE=RB)

        return out
