import torch
import triton
import triton.language as tl


def _parse_einsum(equation, x_shape):
    """Parse a single-input einsum like 'ij->i' (or a list/tuple of the two
    sides) against the input tensor shape.

    Returns (in_dims, out_dims, reduced) where:
      in_dims  - list of input shape entries (in equation order)
      out_dims - list of input dim indices that survive (in output order)
      reduced  - number of summed (reduced) input dims
    """
    # normalize the equation to two plain sequences of letters,
    # accepting either a string ("ij->i") or a list/tuple (["ij", "i"]).
    if isinstance(equation, (list, tuple)):
        lhs = equation[0]
        rhs = equation[1] if len(equation) > 1 else ""
    else:
        lhs, rhs = equation.split("->")
    lhs = list(lhs)
    rhs = list(rhs)
    x_shape = tuple(int(s) for s in x_shape)

    in_dims = list(x_shape)
    out_dims = []
    for c in rhs:
        out_dims.append(lhs.index(c))
    reduced = len(in_dims) - len(out_dims)
    return in_dims, out_dims, reduced


@triton.jit
def _einsum_mul_kernel(
    X,
    OUT,
    in0, in1, in2, in3,
    o0, o1, o2, o3,
    n_out,
    mult,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_out:
        return

    # gather the 4 (possibly dummy) input indices for this output element
    if o0 == -1:
        i0 = 0
    elif o0 == 0:
        i0 = pid
    elif o0 == 1:
        i0 = pid // in1
    elif o0 == 2:
        i0 = pid // (in1 * in2)
    else:
        i0 = pid // (in1 * in2 * in3)

    if o1 == -1:
        i1 = 0
    elif o1 == 0:
        i1 = pid
    elif o1 == 1:
        i1 = pid // in1
    elif o1 == 2:
        i1 = pid // (in1 * in2)
    else:
        i1 = pid // (in1 * in2 * in3)

    if o2 == -1:
        i2 = 0
    elif o2 == 0:
        i2 = pid
    elif o2 == 1:
        i2 = pid // in1
    elif o2 == 2:
        i2 = pid // (in1 * in2)
    else:
        i2 = pid // (in1 * in2 * in3)

    if o3 == -1:
        i3 = 0
    elif o3 == 0:
        i3 = pid
    elif o3 == 1:
        i3 = pid // in1
    elif o3 == 2:
        i3 = pid // (in1 * in2)
    else:
        i3 = pid // (in1 * in2 * in3)

    # linear offset of the base element (reduced dims start at 0)
    base = i0 * in1 * in2 * in3 + i1 * in2 * in3 + i2 * in3 + i3

    # iterate over the reduced (summed) dimensions
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for r in range(0, in3, BLOCK):
        off = r + tl.arange(0, BLOCK)
        m = off < in3
        val = tl.load(X + base + off, mask=m, other=0.0)
        acc += val
    res = tl.sum(acc, axis=0) * mult
    tl.store(OUT + pid, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        in_dims, out_dims, reduced = _parse_einsum(self.dim_string, x.shape)

        # pad to 4 entries
        in4 = list(in_dims) + [1] * (4 - len(in_dims))
        out4 = [d if d < len(in_dims) else -1 for d in out_dims] + [-1] * (4 - len(out_dims))

        in0, in1, in2, in3 = in4
        o0, o1, o2, o3 = out4

        n_out = 1
        for d in in_dims:
            n_out *= d
        for d in out_dims:
            n_out //= in_dims[d]

        out = torch.empty((n_out,), dtype=x.dtype, device=x.device)
        mult = float(self.multipler_value)

        BLOCK = min(256, max(1, in3))
        _einsum_mul_kernel[(n_out,)](
            x, out,
            in0, in1, in2, in3,
            o0, o1, o2, o3,
            n_out,
            mult,
            BLOCK=BLOCK,
        )
        return out
