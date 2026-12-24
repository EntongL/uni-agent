import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool_avgpool_kernel(X, Y,
                            C, H, W,
                            HOUT, WOUT,
                            BLOCK_C: tl.constexpr):
    # Each program handles one (n, oh, ow) output position for a tile of channels.
    # Reference: avg_pool2d(max_pool2d(x, 2, 2), 2, 2)
    # For output (oh, ow) the relevant input window is the 4x4 block at
    # input rows [oh*4, oh*4+4), cols [ow*4, ow*4+4).
    # max_pool2d(2,2) -> 2x2 of 2x2-block maxima; avg_pool2d(2,2) -> mean of those 4.
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    c = tl.arange(0, BLOCK_C)
    c = tl.where(c < C, c, 0)
    cmask = c < C

    r0 = pid_oh * 4          # input row of window top
    w0 = pid_ow * 4          # input col of window left
    base = X + pid_n * C * H * W + c * H * W + r0 * W + w0

    rr = tl.arange(0, 4)
    cc = tl.arange(0, 4)
    win_off = rr[:, None] * W + cc[None, :]   # [4,4] local (rr,cc) linear offset

    # Load full 4x4 window per channel: [BLOCK_C, 4, 4]
    ptrs = base[:, None, None] + win_off[None, :, :]
    val = tl.load(ptrs)                      # [BLOCK_C, 4, 4]

    # max_pool2d(2,2): reshape [BLOCK_C,4,4] -> [BLOCK_C, bi, ri, bj, cj]
    val5 = tl.reshape(val, (BLOCK_C, 2, 2, 2, 2))
    m1 = tl.max(val5, axis=4)                # max over cj -> [BLOCK_C, bi, ri, bj]
    m2 = tl.max(m1, axis=2)                  # max over ri -> [BLOCK_C, bi, bj]

    # avg_pool2d(2,2): mean over the 2x2 of block maxima
    avg = tl.sum(tl.sum(m2, axis=1), axis=1) / 4.0  # [BLOCK_C]

    out = Y + pid_n * C * HOUT * WOUT + c * WOUT + pid_oh * WOUT + pid_ow
    tl.store(out, avg, mask=cmask)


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
