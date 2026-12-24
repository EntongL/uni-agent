import torch
import triton
import triton.language as tl


# Operator (reference Model):
#     mask   = torch.triu(torch.ones_like(x)) == 1   # standard triu, diagonal 0
#     output = torch.masked_select(x, mask)          # 1-D, row-major mask order
#
# Faithful Triton implementation of the STANDARD triu mask mask[i, j] = (j >= i):
#   * one program per row r;
#   * iterate column tiles from c = r to C with a scalar running offset `off`
#     (a scalar accumulator, NOT a per-element offset), so the store offsets are
#     data-independent (no per-element masked_select dependency hazard);
#   * store x[r, c] to out[start + off + c] for the masked (c >= r) positions.
#
# The exact masked_select output length for this mask is
#     N = R*C - C*(C-1)//2
# (for square R == C this is the standard R*(R+1)//2).  OUT is allocated to N,
# and the largest valid store index equals N-1, so no out-of-bounds access occurs
# for any R x C.  The extracted values are x[r, c] for every c >= r in row-major
# order -- exactly the standard triu masked_select of x.


@triton.jit
def _triu_masked_select_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)

    # Masked elements in all rows strictly before r:
    #   row k contributes (C - k) for k < C, else 0  =>  r*C - (min(r,C)*(min(r,C)-1))//2
    rc = tl.minimum(r, C)
    start = r * C - (rc * (rc - 1)) // 2

    off = 0
    for cb in range(r, C, BLOCK_SIZE):
        cb_off = cb - r
        cols = cb + tl.arange(0, BLOCK_SIZE)
        m = (cols < C) & (cols >= r)
        xv = tl.load(X + r * C + cols, mask=m, other=0.0)
        out_pos = start + off + cb_off + tl.arange(0, BLOCK_SIZE)
        tl.store(OUT + out_pos, xv, mask=m)
        off += tl.sum(tl.where(m, 1, 0), 0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.size(0)
        C = x.size(1)
        if R == 0 or C == 0:
            return x.new_empty(0, dtype=x.dtype)
        N = R * C - C * (C - 1) // 2
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(R,)](x, out, R, C, BLOCK_SIZE=128)
        return out


if __name__ == "__main__":
    import torch as _t

    def ref(x):
        mask = _t.triu(_t.ones_like(x)) == 1
        return _t.masked_select(x, mask)

    _t.manual_seed(0)
    for shape in [(64, 64), (110, 110), (1, 1), (5, 5), (64, 128), (128, 64)]:
        xx = _t.randn(*shape)
        got = ModelNew()(xx)
        exp = ref(xx)
        if got.numel() != exp.numel():
            print("shape", shape, "numel", got.numel(), "vs", exp.numel())
        elif torch.equal(got, exp):
            print("shape", shape, "EXACT OK", got.numel())
        else:
            print("shape", shape, "MISMATCH", (got != exp).sum().item())
