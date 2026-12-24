import torch
import triton
import triton.language as tl


@triton.jit
def _triu_argmin_kernel(
    x_ptr,          # contiguous view logically shaped [B*R, C]  (row-major)
    out_ptr,        # shaped [B*R], torch.int64
    R,              # second-to-last dim (rows per matrix)
    C,              # last dim (cols)
    d_diag,         # diagonal offset k
    CBLK: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)   # in [0, B*R); row_id = b*R + r
    r_idx = (row_id % R).to(tl.int32)        # row index within last-two-dim matrix

    c = tl.arange(0, CBLK).to(tl.int32)
    c_in = c < C

    xp = x_ptr + row_id * C + c
    val = tl.load(xp, mask=c_in, other=float("inf"))

    # triu(x, diagonal=k): element (r, c) kept if c >= r + k, else set to 0.0
    keep = c >= (r_idx + d_diag)
    val_kept = tl.where(c_in, tl.where(keep, val, 0.0), float("inf"))

    min_val = tl.min(val_kept)
    BIG = 2 ** 31
    # first occurrence of the minimum == smallest column index among argmin positions
    first_idx = tl.min(tl.where(val_kept == min_val, c, BIG))

    tl.store(out_ptr + row_id, tl.cast(first_idx, out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, diagonal):
        super().__init__()
        self.diagonal = int(diagonal)

    def forward(self, x):
        sd = x.shape
        C = int(sd[-1])
        R = int(sd[-2])
        Bval = 1
        for i in range(x.dim() - 2):
            Bval *= int(sd[i])
        nrows = Bval * R

        flat = x.contiguous().view(nrows, C)
        out = torch.empty(nrows, device=x.device, dtype=torch.int64)

        CBLK = triton.next_power_of_2(C)
        _triu_argmin_kernel[(nrows,)](flat, out, R, C, self.diagonal, CBLK=CBLK)

        return out.view(x.shape[:-1])
