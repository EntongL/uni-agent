import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool_avgpool_kernel(X, Y,
                            C, H, W,
                            HOUT, WOUT,
                            BLOCK_C: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    c = tl.arange(0, BLOCK_C)
    i = tl.arange(0, 4)
    j = tl.arange(0, 4)

    # Load the 4x4 spatial window starting at (pid_oh*4, pid_ow*4).
    # win[c, i, j] = X[n, c, pid_oh*4 + i, pid_ow*4 + j]  for c in 0..C, i,j in 0..3
    ptr = (X + pid_n * C * H * W
           + c[:, None, None] * H * W
           + (pid_oh * 4 + i[None, :, None]) * W
           + (pid_ow * 4 + j[None, None, :]))
    win = tl.load(ptr)  # [BLOCK_C, 4, 4]

    # Row/col sub-block masks, broadcast to [1,4,4].
    row0 = (i < 2)[None, :, None]
    row1 = (i >= 2)[None, :, None]
    col0 = (j < 2)[None, None, :]
    col1 = (j >= 2)[None, None, :]

    ninf = tl.full((BLOCK_C, 4, 4), -float('inf'), dtype=win.dtype)

    # max over the j (col) dim then the i (row) dim of each masked 2x2 sub-block.
    m00 = tl.max(tl.max(tl.where(row0 & col0, win, ninf), axis=2), axis=1)
    m01 = tl.max(tl.max(tl.where(row0 & col1, win, ninf), axis=2), axis=1)
    m10 = tl.max(tl.max(tl.where(row1 & col0, win, ninf), axis=2), axis=1)
    m11 = tl.max(tl.max(tl.where(row1 & col1, win, ninf), axis=2), axis=1)

    # avg_pool2d(kernel=2, stride=2): mean over the 2x2 of sub-block maxima.
    avg = (m00 + m01 + m10 + m11) / 4.0  # [BLOCK_C]

    out = Y + pid_n * C * HOUT * WOUT + c * WOUT + pid_oh * WOUT + pid_ow
    tl.store(out, avg)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HOUT = H // 4
        WOUT = W // 4
        out = torch.empty((N, C, HOUT, WOUT), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C)
        grid = (N, HOUT, WOUT)
        _maxpool_avgpool_kernel[grid](
            x, out, C, H, W, HOUT, WOUT,
            BLOCK_C=BLOCK_C,
        )
        return out
