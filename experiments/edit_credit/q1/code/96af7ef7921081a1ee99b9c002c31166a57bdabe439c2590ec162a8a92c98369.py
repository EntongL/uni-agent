import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_masked_fill_kernel(X, MASK, OUT,
                             B, C, H, W,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # over B*C*H rows
    # decompose row into (b, c, h)
    HW = H * W
    cb_hw_division = W * H
    # We treat inner axis flattened. Actually easier: each program handles one (b,c,h) row of width W
    h_idx_w_row_total = B * C * H
    # row index within flattened BH rows
    h_local = row % H
    ch_local = row // H  # B*C
    c_local = ch_local % C
    b_local = ch_local // C

    offs = tl.arange(0, BLOCK_SIZE)
    mask_w = offs < W

    x_base = ((b_local * C + c_local) * H + h_local) * W
    x_ptrs = X + x_base + offs
    xv = tl.load(x_ptrs, mask=mask_w)
    xc = tl.ceil(xv)

    # mask[b, 0, h_local, w]
    m_base = (b_local * 1 * H + h_local) * W  # mask has C=1
    m_ptrs = MASK + m_base + offs
    mv = tl.load(m_ptrs, mask=mask_w)
    res = tl.where(mv, 0.0, xc)
    tl.store(OUT + x_base + offs, res, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        rows = B * C * H
        BLOCK_SIZE = triton.next_power_of_2(W)
        _ceil_masked_fill_kernel[(rows,)](x, mask, out, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
