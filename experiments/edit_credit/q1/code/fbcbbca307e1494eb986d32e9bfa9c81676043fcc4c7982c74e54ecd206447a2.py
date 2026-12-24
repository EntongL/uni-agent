import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rows_kernel(X_ptr, OUT_ptr, BM: tl.constexpr, J: tl.constexpr):
    """Compute out[j, e, n] = the ascending rank (== argsort index) of source index
    n within the contiguous length-J row x[j, e, 0..J-1], for a contiguous
    [J, B*M, J, J] tensor (J == dim-axis size; rows of J consecutive floats).

    torch.argsort(x, dim) is a permutation per (B*M) row: row[d] = source index of
    the d-th smallest value, ties -> smaller source index.  The ascending rank of
    source index n equals the number of strictly-smaller values, i.e. the argsort
    index under distinct values.  Each program handles one row (j, e); it reads the
    J consecutive values (stride 1) and ranks them in float32 with a fused
    (value, index) key (bitcast int32 -> float32, + index for the stable tiebreak).
    """
    j = tl.program_id(0)
    e = tl.program_id(1)
    offs = tl.arange(0, J)
    rowbase = (j * BM + e) * J

    vals = tl.load(X_ptr + rowbase + offs)  # [J], the contiguous length-J row

    # Stable ascending rank of each source index: count values strictly smaller,
    # tie broken toward the smaller source index (matches stable torch.argsort).
    vkey = vals.to(tl.int32, bitcast=True).to(tl.float32) + offs.to(tl.float32)
    rank = tl.sum(tl.where(vkey[None, :] < vkey[:, None], 1, 0).to(tl.int32), 1)

    tl.store(OUT_ptr + (j * BM + e) * J + offs, rank.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        nd = x.dim()
        dim = self.dim
        if dim < 0:
            dim += nd

        # The dim axis must be contiguous: when it is not (dim is not the last
        # axis), fold the leading (batch) axis and the dim axis into the front
        # (both stride-1), keep the contiguous trailing block intact, and place
        # the last two axes last so each length-J argsort row is a stride-1 span.
        if dim != nd - 1:
            perm = [0, dim] + list(range(1, dim)) + list(range(dim + 1, nd - 1)) + [nd - 1, nd - 2]
            xv = x.permute(perm).contiguous()
            B = xv.shape[0]
            J = xv.shape[1]
            BM = x.numel() // (B * J * J)
            xv = xv.view(J, BM, J, J)
            out = torch.empty(B * J * BM * J * J, device=x.device, dtype=torch.int64)
            _argsort_rows_kernel[(J, BM)](xv, out, BM, J)
            return out.view([B, -1])

        # dim is the last (contiguous) axis: each row is already a stride-1 span.
        J = shape[dim]
        BM = x.numel() // J
        xv = x.reshape(BM, J)
        out = torch.empty(BM * J, device=x.device, dtype=torch.int64)
        _argsort_rows_kernel[(BM,)](xv, out, BM, J)
        return out.view(shape)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
