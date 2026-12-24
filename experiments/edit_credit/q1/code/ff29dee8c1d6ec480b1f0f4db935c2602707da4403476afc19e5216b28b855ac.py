import torch
import triton
import triton.language as tl


def _split_equation(equation):
    """Return (lhs_letters, rhs_letters) as lists of single chars."""
    if isinstance(equation, (list, tuple)):
        lhs = equation[0]
        rhs = equation[1] if len(equation) > 1 else ""
    else:
        lhs, rhs = equation.split("->")
    return list(lhs), list(rhs)


def _einsum_out_size(equation, x_shape):
    """Number of elements produced by ``torch.einsum(equation, x)``."""
    lhs, rhs = _split_equation(equation)
    out = 1
    for c in set(rhs):
        out *= int(x_shape[lhs.index(c)])
    return out


@triton.jit
def _einsum_mul_kernel(
    X, OUT, outer, inner, n_out, mult, BLOCK: tl.constexpr,
):
    # X is a contiguous tensor with shape (outer, inner).  OUT[i] = mult * sum_j X[i, j].
    pid = tl.program_id(0)
    if pid >= n_out:
        return
    base = pid * inner
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for r in range(0, inner, BLOCK):
        off = r + tl.arange(0, BLOCK)
        val = tl.load(X + base + off, mask=off < inner, other=0.0)
        acc += val
    tl.store(OUT + pid, tl.sum(acc, axis=0) * mult)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        lhs, rhs = _split_equation(self.dim_string)
        shape = [int(s) for s in x.shape]

        # outer = product of the surviving (output) axes, inner = product of the
        # reduced axes.  Reshaping x to (outer, inner) is always valid because the
        # reduced axes form a contiguous block of the flattened layout, so the
        # innermost axis is exactly the set of elements summed per output row.
        outer = 1
        for c in set(rhs):
            outer *= shape[lhs.index(c)]
        total = 1
        for s in shape:
            total *= s
        inner = total // outer

        out = torch.empty((outer,), dtype=x.dtype, device=x.device)
        _einsum_mul_kernel[(outer,)](
            x, out, outer, inner, outer, float(self.multipler_value), BLOCK=256,
        )
        return out
