import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_flat(x_ptr, out_ptr, ROWS, COLS, C,
                   BLOCK_SIZE: tl.constexpr):
    # out[r, c] = log2( max over C contiguous input columns of row r )
    # x layout: [ROWS, C*COLS]; out layout: [ROWS, COLS]
    pid = tl.program_id(0)
    row = pid // COLS
    col = pid % COLS

    c = tl.arange(0, BLOCK_SIZE)
    offs = x_ptr + row * (C * COLS) + col * C + c

    m = tl.full((BLOCK_SIZE,), float('-inf'), dtype=tl.float32)
    for _ in range(C):
        vals = tl.load(offs, mask=c < C, other=float('-inf'))
        m = tl.maximum(m, vals)
        offs += COLS

    y = tl.log2(tl.max(m))
    tl.store(out_ptr + row * COLS + col, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, D = x.shape
        out = torch.empty((N, 1, H, D), device=x.device, dtype=x.dtype)

        # Flat contiguous-2D reduction over the C (channel) dimension.
        ROWS = N * H
        COLS = D
        BLOCK_SIZE = triton.next_power_of_2(C)

        _max_log2_flat[(ROWS * COLS,)](x, out, ROWS, COLS, C,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
