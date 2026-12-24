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
    # out[i,j] = in[pid_oh*4 + i, pid_ow*4 + j] for i,j in 0..3
    i4 = tl.arange(0, 4)
    offs = (pid_oh * 4 + i4[None, :, None]) * W + (pid_ow * 4 + i4[:, None, None])
    ptrs = X + pid_n * C * H * W + c[:, None, None] * H * W + offs
    win = tl.load(ptrs)

    # max_pool2d(kernel=2, stride=2) over the 4x4 window -> 2x2 of 2x2-block maxima
    m00 = tl.max(win[:, 0:2, 0:2], axis=1)
    m01 = tl.max(win[:, 0:2, 2:4], axis=1)
    m10 = tl.max(win[:, 2:4, 0:2], axis=1)
    m11 = tl.max(win[:, 2:4, 2:4], axis=1)

    # avg_pool2d(kernel=2, stride=2) over the 2x2 window -> mean of the 4 maxima
    avg = (m00 + m01 + m10 + m11) / 4.0

    out = Y + pid_n * C * HOUT * WOUT + c[:, None] * WOUT + pid_oh * WOUT + pid_ow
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
