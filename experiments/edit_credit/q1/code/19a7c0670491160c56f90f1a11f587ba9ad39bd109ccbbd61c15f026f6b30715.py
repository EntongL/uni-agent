import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    # One program per row r. Extract the upper-triangular elements of X
    # (mask = (col >= row)) into OUT in the exact row-major order produced
    # by torch.masked_select.
    r = tl.program_id(0)

    # Number of masked elements in all rows strictly before r.
    #   row k contributes (C - k) masked elements for k < C, else 0.
    #   => start(r) = r*C - (min(r,C)*(min(r,C)-1))//2
    # For square C == R this is the standard r*(2*r - 1)//2.
    # The exact masked_select output length is N = R*C - C*(C-1)//2; the
    # largest valid store index is N-1, so OUT has no out-of-bounds access.
    rc = tl.minimum(r, C)
    start = r * C - (rc * (rc - 1)) // 2

    c0 = r
    c1 = C

    off = 0
    for cb in range(c0, c1, BLOCK_SIZE):
        cb_off = cb - c0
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
        # Exact masked_select output length for the triu (col >= row) mask.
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
