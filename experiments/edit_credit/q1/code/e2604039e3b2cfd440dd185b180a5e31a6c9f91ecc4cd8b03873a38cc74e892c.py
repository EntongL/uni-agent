import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cp1d_transpose_flat_kernel(
    X, OUT,
    M, N, OW,          # x (M, N); out (N, OW) where OW = M + P0 + P1
    P0, P1, PV,
    TOTAL,
    BLOCK_E: tl.constexpr,
):
    # Flat over output elements. out is (N, OW) row-major, total = N*OW.
    # out[i, j] = x[j - P0, i] if (0 <= j-P0 < M) and (0 <= i < N) else PV
    #   where x is (M, N): x[r, c] at addr r*N + c, r in [0,M), c in [0,N)
    base = tl.program_id(0).to(tl.int64) * BLOCK_E
    offs = base + tl.arange(0, BLOCK_E)
    evalid = offs < TOTAL

    i = offs // OW            # out row  -> x column c = i, must be < N
    j = offs - i * OW         # out col  -> x row r = j - P0, must be in [0, M)
    r = j - P0

    data_ok = (r >= 0) & (r < M) & (i >= 0) & (i < N) & evalid
    # clamp source coords to in-bounds for safe pointer arithmetic
    r_c = tl.where(r >= 0, r, 0)
    r_c = tl.where(r_c < M, r_c, 0)
    i_c = tl.where(i < N, i, 0)
    i_c = tl.where(i_c >= 0, i_c, 0)

    x_addr = r_c.to(tl.int64) * N + i_c
    xv = tl.load(X + x_addr, mask=evalid, other=0.0)
    val = tl.where(data_ok, xv, PV)

    tl.store(OUT + offs, val, mask=evalid)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        dim1 = self.dim1
        dim2 = self.dim2
        p0, p1 = self.pad_size
        pv = float(self.pad_value)

        if x.dim() == 2 and dim1 == 0 and dim2 == 1:
            M, N = x.shape  # x (M, N); xT (N, M); out (N, M + p0 + p1)
            OW = M + p0 + p1
            total = N * OW
            out = torch.empty((N, OW), device=x.device, dtype=x.dtype)
            BLOCK_E = 128
            grid = (triton.cdiv(total, BLOCK_E),)
            _cp1d_transpose_flat_kernel[grid](
                x, out, M, N, OW, p0, p1, pv, total,
                BLOCK_E=BLOCK_E,
            )
            return out

        # General transpose-then-ConstantPad1d(last dim) implemented in Triton.
        xt = torch.transpose(x, dim1, dim2).contiguous()
        shp = list(xt.shape)
        last = shp[-1]
        OW = last + p0 + p1
        lead = 1
        for d in shp[:-1]:
            lead *= d
        total = lead * OW
        out = torch.empty(shp[:-1] + [OW], device=x.device, dtype=xt.dtype)
        # out[lead_idx, j] = xt[lead_idx, j - p0] if 0<=j-p0<last else pv
        # xt flat addr = lead_idx*last + (j-p0); out flat addr = lead_idx*OW + j
        BLOCK_E = 128
        grid = (triton.cdiv(total, BLOCK_E),)
        _cp1d_general_kernel[grid](
            xt, out, lead, last, OW, p0, pv, total, BLOCK_E=BLOCK_E,
        )
        return out


@triton.jit
def _cp1d_general_kernel(
    XT, OUT, LEAD, LAST, OW, P0, PV, TOTAL,
    BLOCK_E: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_E
    offs = base + tl.arange(0, BLOCK_E)
    evalid = offs < TOTAL
    li = offs // OW
    j = offs - li * OW
    r = j - P0
    data_ok = (r >= 0) & (r < LAST) & evalid
    r_c = tl.where(r >= 0, r, 0)
    r_c = tl.where(r_c < LAST, r_c, 0)
    xt_addr = li.to(tl.int64) * LAST + r_c
    xv = tl.load(XT + xt_addr, mask=evalid, other=0.0)
    val = tl.where(data_ok, xv, PV)
    tl.store(OUT + offs, val, mask=evalid)


# Define the inputs for the model
def get_inputs():
    batch_size = 16
    sequence_length = 128
    x = torch.randn(batch_size, sequence_length)
    return [x]


# Define the required inputs for initialization
def get_init_inputs():
    dim1 = 0
    dim2 = 1
    pad_size = (3, 3)
    pad_value = 0
    return [dim1, dim2, pad_size, pad_value]
