import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, R, C,
                               b, IT: tl.constexpr, JT: tl.constexpr):
    # masked_select(x, triu(ones_like(x)) == 1) over the leading two dims.
    # Output is 1D, length total = R*C - R*(R-1)//2, ordered row-major:
    #   row r contributes columns j = r..C-1 (ascending j), rows ascending.
    # Each program covers one row tile [b, b+IT) x all C columns. Within the tile
    # the 2D selection mask is (i - b) >= j  (element (i,j) selected iff i >= j),
    # and its output index k = cumsum(mask, row-major) - 1 + mask. Because every
    # program spans full-width (all C) rows, row-major cumsum inside a tile equals
    # the masked_select order exactly; no inter-program coupling is needed.
    it = tl.arange(0, IT)
    jt = tl.arange(0, JT)
    it2 = it[:, None]                 # (IT,1)
    jt2 = jt[None, :]                 # (1,JT)

    i = b + it2                       # (IT,1) global row
    j = jt2                           # (1,JT) global col
    in_r = i < R                      # (IT,1)
    in_c = j < C                      # (1,JT)
    m = in_r & in_c & (it2 >= jt2)    # (IT,JT) selection mask

    m_i = m.to(tl.int32)
    cumsum = tl.cumsum(m_i, 0)        # row-major cumsum (rank-2)
    k = cumsum - 1 + m_i              # 0-based position of each selected element

    xoff = i * C + j                  # (IT,JT) x_flat(i, j)
    val = tl.load(x_ptr + xoff, mask=m, other=0.0)
    tl.store(out_ptr + k, val, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        total = R * C - R * (R - 1) // 2
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty((total,), dtype=x.dtype, device=x.device)

        JT = triton.next_power_of_2(C)
        if JT <= 0 or JT > 65536:
            JT = 65536
        IT = triton.next_power_of_2(R)
        if IT <= 0 or IT > 65536:
            IT = 65536
        nrow = (R + IT - 1) // IT     # number of row tiles (programs)
        _triu_masked_select_kernel[(nrow,)](x, out, R, C, 0, IT=IT, JT=JT)
        return out
