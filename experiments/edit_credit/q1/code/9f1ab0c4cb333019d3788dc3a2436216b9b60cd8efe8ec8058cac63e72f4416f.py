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
    c = tl.where(c < C, c, 0)

    # Load the 4x4 spatial window starting at (pid_oh*4, pid_ow*4).
    # win[c, i, j] = X[n, c, pid_oh*4 + i, pid_ow*4 + j]  for i,j in 0..3
    i4 = tl.arange(0, 4)
    offs = (pid_oh * 4 + i4[None, :, None]) * W + (pid_ow * 4 + i4[:, None, None])
    win = tl.load(X + pid_n * C * H * W + c[:, None, None] * H * W + offs)

    # Split the 4x4 spatial window into four 2x2 sub-blocks:
    # block[c, bh, bw, ih, jw] = win[c, bh*2 + ih, bw*2 + jw]
    block = tl.reshape(win, (BLOCK_C, 2, 2, 2, 2))

    # max_pool2d(kernel=2, stride=2): max over each 2x2 sub-block (ih, jw)
    maxes = tl.max(block, axis=(3, 4))         # [BLOCK_C, 2, 2]

    # avg_pool2d(kernel=2, stride=2): mean over the 2x2 of sub-block maxima
    avg = tl.sum(maxes, axis=(1, 2)) / 4.0     # [BLOCK_C]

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
