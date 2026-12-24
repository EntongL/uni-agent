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
    a = tl.arange(0, 2)
    b = tl.arange(0, 2)

    # base[c] = &X[n, c, pid_oh*4, pid_ow*4]
    base = X + pid_n * C * H * W + c * H * W + pid_oh * (4 * W) + pid_ow * 4

    # Each 2x2 sub-block is a contiguous 4-float row segment: rows are W apart.
    # Load it as [BLOCK_C, 4] with the 4 elements at linear offsets 0,1,W,W+1.
    e = tl.arange(0, 4)
    lin = tl.where(e < 2, e, W + (e - 2))            # [4] -> 0,1,W,W+1
    linb = lin[None, :]
    cb = c[:, None]

    m00 = tl.max(tl.load(base[:, None] + linb), axis=1)   # [BLOCK_C]
    m01 = tl.max(tl.load(base[:, None] + 2 + linb), axis=1)
    m10 = tl.max(tl.load(base[:, None] + 2 * W + linb), axis=1)
    m11 = tl.max(tl.load(base[:, None] + 2 * W + 2 + linb), axis=1)

    # avg_pool2d(kernel=2, stride=2): mean over the 2x2 of sub-block maxima.
    avg = (m00 + m01 + m10 + m11) / 4.0              # [BLOCK_C]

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
