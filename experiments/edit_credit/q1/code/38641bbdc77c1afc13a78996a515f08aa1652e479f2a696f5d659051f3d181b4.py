import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, R, C,
                               IT: tl.constexpr, JT: tl.constexpr):
    # masked_select(x, triu(ones_like(x)) == 1) over the leading two dims.
    # Output is 1D, length total = sum_r (C - r) (for R <= C), ordered row-major:
    #   row r (r = 0..R-1) contributes columns j = r..C-1, in ascending j.
    # Program covers row block [b, b+IT) x col block [0, C). Within the tile, the
    # 2D mask is (i - b) >= j (element (i,j) selected iff i >= j). Each selected
    # element's output index k = (cumsum of selected-before-it within tile) - 1 + mask.
    # cumsum is row-major over the tile, which matches ascending j within a row and
    # ascending rows, i.e. exactly the masked_select order.
    b = tl.program_id(0)

    it = tl.arange(0, IT)
    jt = tl.arange(0, JT)
    it2 = it[:, None]                 # (IT, 1)
    jt2 = jt[None, :]                 # (1, JT)

    i = b + it2                       # (IT,1) global row
    j = jt2                           # (1,JT) global col
    in_r = i < R                      # (IT,1)
    in_c = j < C                      # (1,JT)
    m = in_r & in_c & (it2 >= jt2)    # (IT,JT) triu selection mask

    cnt = tl.sum(m.to(tl.int32))      # rank-0 scalar: #selected in tile
    cumsum = tl.cumsum(m.to(tl.int32), 0)   # row-major cumsum (rank-2)

    # k: 0-based position of this selected element within the tile (== its global
    # output index since tile starts at output 0). cumsum counts selected <= this
    # element, so k = cumsum - 1 + m.
    k = cumsum - 1 + m.to(tl.int32)

    xoff = i * C + j                  # (IT,JT) x_flat(i, j)
    val = tl.load(x_ptr + xoff, mask=m, other=0.0)
    tl.store(out_ptr + k, val, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        total = R * C
        for r in range(R):
            total -= (C - r)
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty((total,), dtype=x.dtype, device=x.device)

        IT = triton.next_power_of_2(R)
        JT = triton.next_power_of_2(C)
        # Program grid = number of row tiles; each tile spans all C columns so
        # cumsum stays row-major contiguous across tiles (no inter-program coupling).
        _triu_masked_select_kernel[(IT,)](x, out, R, C, IT=IT, JT=JT)
        return out
