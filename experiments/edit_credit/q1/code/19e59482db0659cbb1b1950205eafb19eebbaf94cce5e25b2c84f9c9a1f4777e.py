import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(x_ptr, out_ptr,
                      R, C, P, DIM,
                      R_IN, R_OUT, R_OUT2, R_IN2, R_OUT22, R_IN22,
                      C_IN, C_OUT, C_OUT2, C_IN2, C_OUT22, C_IN22,
                      P_IN, P_OUT, P_OUT2, P_IN2, P_OUT22, P_IN22):
    row = tl.program_id(0)
    col = tl.program_id(1)

    # tril mask (2D output), computed in float to avoid integer overflow
    keep = ((row + 0.0) >= (col + 0.0)).to(tl.float32)

    # map logical 3D indices (i, j, k) -> flat x index
    # R = dim-1, C = dim+1, P = other dim
    Rr = R * row
    Cc = C * col
    Pr = P * 0
    base = (R_IN * Rr) + (C_IN * Cc) + (P_IN * Pr)

    Rr2 = R_OUT * row
    Cc2 = C_OUT * col
    Pr2 = P_OUT * 0
    base2 = (R_IN2 * Rr2) + (C_IN2 * Cc2) + (P_IN2 * Pr2)

    Rr3 = R_OUT2 * row
    Cc3 = C_OUT2 * col
    Pr3 = P_OUT2 * 0
    base3 = (R_IN22 * Rr3) + (C_IN22 * Cc3) + (P_IN22 * Pr3)

    Rr4 = R_OUT22 * row
    Cc4 = C_OUT22 * col
    Pr4 = P_OUT22 * 0
    base4 = (R_IN22 * Rr4) + (C_IN22 * Cc4) + (P_IN22 * Pr4)

    prod = tl.where(DIM == 0, tl.load(x_ptr + base), 1.0)
    prod = tl.where(DIM == 1, tl.load(x_ptr + base2), prod)
    prod = tl.where(DIM == 2, tl.load(x_ptr + base3), prod)
    prod = tl.where(DIM == 3, tl.load(x_ptr + base4), prod)

    tl.store(out_ptr + (row * C + col), keep * prod)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        shape = list(x.shape)
        dtype = x.dtype

        if dim == 0:
            R, C, P = 1, 2, 3
        elif dim == 1:
            R, C, P = 1, 3, 2
        elif dim == 2:
            R, C, P = 1, 1, 3
        else:
            R, C, P = 1, 1, 1

        if R == 1:
            R_IN = 1
        else:
            R_IN = shape[1] * shape[2]
        if C == 1:
            C_IN = 1
        else:
            C_IN = shape[0] * shape[2]
        if P == 1:
            P_IN = 1
        else:
            P_IN = shape[0] * shape[1]

        if R == 2:
            R_OUT = 1
        else:
            R_OUT = shape[1]
        if C == 2:
            C_OUT = 1
        else:
            C_OUT = shape[0]
        if P == 2:
            P_OUT = 1
        else:
            P_OUT = shape[1]

        if R == 3:
            R_OUT2 = 1
        else:
            R_OUT2 = shape[1]
        if C == 3:
            C_OUT2 = 1
        else:
            C_OUT2 = shape[0]
        if P == 3:
            P_OUT2 = 1
        else:
            P_OUT2 = shape[2]

        if R == 1:
            R_OUT22 = 1
        else:
            R_OUT22 = shape[1]
        if C == 1:
            C_OUT22 = 1
        else:
            C_OUT22 = shape[0]
        if P == 1:
            P_OUT22 = 1
        else:
            P_OUT22 = shape[2]

        out = torch.empty(shape[0], shape[1], dtype=dtype, device=x.device)
        grid = (shape[0], shape[1])
        _prod_tril_kernel[grid](
            x, out,
            R, C, P, dim,
            R_IN, R_OUT, R_OUT2, R_IN2, R_OUT22, R_IN22,
            C_IN, C_OUT, C_OUT2, C_IN2, C_OUT22, C_IN22,
            P_IN, P_OUT, P_OUT2, P_IN2, P_OUT22, P_IN22,
        )
        return out


if __name__ == "__main__":
    # local CPU smoke test (evaluator runs on NPU server)
    from torch.utils._pytree import tree_leaves  # noqa: F401

    def _ref(x, dim):
        y = torch.prod(x, dim=dim)
        return torch.tril(y)

    ok = True
    for dim in (0, 1, 2):
        x = torch.randn(3, 4, 5)
        m = ModelNew(dim)
        got = m(x)
        exp = _ref(x, dim)
        if got.shape != exp.shape:
            ok = False
            print("SHAPE MISMATCH", dim, got.shape, exp.shape)
        else:
            mx = (got - exp).abs().max().item()
            print("dim", dim, "shape", tuple(got.shape), "maxabs", mx)
            if not torch.allclose(got, exp, atol=1e-5):
                ok = False
    print("CPU_SMOKE_OK" if ok else "CPU_SMOKE_FAIL")
