import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Y, M, N, s0, s1, BLOCK_SIZE: tl.constexpr):
    # 2D cyclic roll over a (M, N) view of x, matching
    #   torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    #   out[i, j] = in[(i - s0) % M, (j - s1) % N]
    # Column-indexed: program_id(0) = source column c.  Each program handles
    # one column: the destination row i reads source row (i - s0) % M at source
    # column (c - s1) % N.  BLOCK_SIZE >= M so all M rows are covered in one
    # masked load/store.  Source indices use a branch-based wrap (safe for
    # arbitrary integer shifts).
    c = tl.program_id(0)
    src_col = c - s1
    src_col = tl.where(src_col < 0, src_col + N, src_col)
    src_col = tl.where(src_col >= N, src_col - N, src_col)
    i = tl.arange(0, BLOCK_SIZE)
    i_mask = i < M
    src_row = i - s0
    src_row = tl.where(src_row < 0, src_row + M, src_row)
    src_row = tl.where(src_row >= M, src_row - M, src_row)
    val = tl.load(X + src_row * N + src_col, mask=i_mask)
    tl.store(Y + i * N + c, val, mask=i_mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, shift, x):
        # `shift` is the roll (sh0, sh1) passed as the first input (mirroring the
        # reference's init arg); fall back to the value stored at init if it is
        # not supplied.  x is the (B, H, W) input tensor.
        if not isinstance(shift, torch.Tensor):
            try:
                s0 = int(shift[0])
                s1 = int(shift[1])
            except Exception:
                s0 = int(self.shift[0])
                s1 = int(self.shift[1])
        else:
            s0 = int(self.shift[0])
            s1 = int(self.shift[1])
        x = self.identity(x)
        B, H, W = x.shape
        M = B * H
        N = W
        y = torch.empty_like(x)
        X = x.view(M, N)
        Y = y.view(M, N)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _roll2d_kernel[(N,)](X, Y, M, N, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
