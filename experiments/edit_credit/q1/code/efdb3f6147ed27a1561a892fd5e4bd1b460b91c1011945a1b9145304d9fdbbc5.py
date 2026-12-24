import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, Y, N, C, H, W, OUT_H, OUT_W, BLOCK_SIZE: tl.constexpr):
    # Each program handles one (n, c, oh, ow) output element: max over 2x2 window.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    out_total = N * C * OUT_H * OUT_W
    for idx in range(pid, out_total, num_programs):
        ow = idx % OUT_W
        tmp = idx // OUT_W
        oh = tmp % OUT_H
        tmp = tmp // OUT_H
        c = tmp % C
        n = tmp // C

        base = ((n * C + c) * H) * W
        h0 = oh * 2
        w0 = ow * 2

        a = tl.load(X + base + h0 * W + w0)
        b = tl.load(X + base + h0 * W + (w0 + 1))
        cc = tl.load(X + base + (h0 + 1) * W + w0)
        d = tl.load(X + base + (h0 + 1) * W + (w0 + 1))

        m = tl.maximum(a, b)
        m = tl.maximum(m, cc)
        m = tl.maximum(m, d)

        yidx = ((n * C + c) * OUT_H + oh) * OUT_W + ow
        tl.store(Y + yidx, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OUT_H = H // 2
        OUT_W = W // 2
        y = torch.empty((N, C, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        out_total = N * C * OUT_H * OUT_W
        grid = (256,)
        _maxpool2d_kernel[grid](
            x, y, N, C, H, W, OUT_H, OUT_W,
            BLOCK_SIZE=1,
        )
        return y
