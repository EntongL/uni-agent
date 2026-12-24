import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_kernel(x_ptr, out_ptr,
                   M,
                   S0, S1, S2, S3, S4,
                   O0, O1, O2, O3, O4,
                   V0, V1, V2, V3, V4,
                   R0, R1, R2, R3, R4,
                   NDIM, DIM,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = O0 * O1 * O2 * O3 * O4
    mask = offs < total
    idx = tl.where(mask, offs, 0)

    d4 = idx % O4
    d3 = (idx // O4) % O3
    d2 = (idx // (O4 * O3)) % O2
    d1 = (idx // (O4 * O3 * O2)) % O1
    d0 = idx // (O4 * O3 * O2 * O1)

    # inverse map per dim: o_dim -> (s_dim, r)
    dim = DIM
    if dim == 0:
        s0 = d0 // V0
        r0 = d0 % V0
    else:
        s0 = d0
        r0 = 0
    if dim == 1:
        s1 = d1 // V1
        r1 = d1 % V1
    else:
        s1 = d1
        r1 = 0
    if dim == 2:
        s2 = d2 // V2
        r2 = d2 % V2
    else:
        s2 = d2
        r2 = 0
    if dim == 3:
        s3 = d3 // V3
        r3 = d3 % V3
    else:
        s3 = d3
        r3 = 0
    if dim == 4:
        s4 = d4 // V4
        r4 = d4 % V4
    else:
        s4 = d4
        r4 = 0

    # source linear index with dim-dim stride set to R_d (broadcast repeat)
    lin = (((((s0 * S1 + s1) * S2 + s2) * S3 + s3) * S4 + s4)
           + r0 * (R0 - S0) + r1 * (R1 - S1) + r2 * (R2 - S2)
           + r3 * (R3 - S3) + r4 * (R4 - S4))

    val = tl.load(x_ptr + lin, mask=mask)
    val = tl.math.tan(val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        shape = list(x.shape)
        while len(shape) < 5:
            shape.append(1)
        S0, S1, S2, S3, S4 = shape
        v = self.repeat_interleave_values
        while len(v) < 5:
            v.append(1)
        V0, V1, V2, V3, V4 = v
        R0 = S0 * V0
        R1 = S1 * V1
        R2 = S2 * V2
        R3 = S3 * V3
        R4 = S4 * V4
        out_shape = [S0 * V0, S1 * V1, S2 * V2, S3 * V3, S4 * V4]
        O0, O1, O2, O3, O4 = out_shape
        total = O0 * O1 * O2 * O3 * O4
        out = torch.empty((R0, R1, R2, R3, R4), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ri_tan_kernel[grid](
            x, out,
            S0 * S1 * S2 * S3 * S4,
            S0, S1, S2, S3, S4,
            O0, O1, O2, O3, O4,
            V0, V1, V2, V3, V4,
            R0, R1, R2, R3, R4,
            ndim, self.repeat_interleave_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        out = out.reshape(shape[:ndim])
        return out


if __name__ == "__main__":
    def _ref(x, vals, dim):
        try:
            return torch.repeat_interleave(x, vals, dim)
        except TypeError:
            return torch.repeat_interleave(x, repeats=vals, dim=dim)

    torch.manual_seed(0)
    cases = []
    for ndim in range(1, 6):
        for dim in range(ndim):
            for vals in ([3], [2, 4], [3, 2, 2], [1, 5, 2, 3], [2, 3, 1, 4, 2]):
                shape = tuple(max(1, s) for s in [7, 5, 4, 3, 2][:ndim])
                cases.append((ndim, dim, vals, shape))

    ok = True
    for ndim, dim, vals, shape in cases:
        x = torch.randn(*shape, dtype=torch.float32)
        rep = _ref(x, vals, dim)
        y_ref = torch.tan(rep)
        m = ModelNew(vals, dim)
        y_new = m.forward(x)
        if y_new.shape != y_ref.shape:
            print("SHAPE MISMATCH", ndim, dim, vals, shape, y_new.shape, y_ref.shape)
            ok = False
            continue
        diff = (y_new - y_ref).abs().max().item()
        if diff > 1e-4:
            print("NUM MISMATCH", ndim, dim, vals, shape, diff)
            ok = False
    print("ALL OK" if ok else "FAILURES ABOVE")
