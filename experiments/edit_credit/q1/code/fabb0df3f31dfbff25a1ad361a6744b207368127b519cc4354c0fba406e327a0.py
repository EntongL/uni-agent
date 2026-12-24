import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(X, OUT, NCHW, H, W,
                NC, NH,
                PTILE_CH, PTILE_W,
                MODE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_ch = pid_ch * PTILE_CH + tl.arange(0, PTILE_CH)
    offs_w = pid_w * PTILE_W + tl.arange(0, PTILE_W)
    base = pid_n * NCHW

    if MODE == 0:
        col_off = offs_ch[:, None] * W + offs_w[None, :]
        gridv = offs_ch[:, None] * W + offs_w[None, :]
        wmask = offs_w[None, :] < W
        for c in tl.range(0, NC):
            rowok = offs_ch[:, None] < c * H + H
            m = rowok & wmask
            xrow = tl.load(X + base + c * (H * W) + col_off, mask=m, other=0.0)
            acc = tl.cumsum(xrow, 0)
            tl.store(OUT + base + c * (H * W) + col_off, acc + gridv.to(X.dtype.element_ty), mask=m)
    else:
        col_off = offs_ch[:, None] + offs_w[None, :]
        gridv = offs_ch[:, None] * W + offs_w[None, :]
        wmask = offs_w[None, :] < W
        for h in tl.range(0, NH):
            rowok = offs_ch[:, None] < h * W + W
            m = rowok & wmask
            xrow = tl.load(X + base + h + col_off, mask=m, other=0.0)
            acc = tl.cumsum(xrow, 0)
            tl.store(OUT + base + h + col_off, acc + gridv.to(X.dtype.element_ty), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dtype = x.dtype
        dev = x.device
        B, C, H, W = x.shape
        x2d = x.reshape(B, C * H * W)

        def cs(x2d, B, C, H, W, MODE):
            out = torch.empty_like(x2d)
            CH = C * H
            PTILE_CH = 8
            PTILE_W = 4
            NC = C if MODE == 0 else 1
            NH = 1 if MODE == 0 else H
            grid = (B, triton.cdiv(CH, PTILE_CH), triton.cdiv(W, PTILE_W))
            _fwd_kernel[grid](x2d, out, C * H * W, H, W, NC, NH,
                              PTILE_CH, PTILE_W, MODE=MODE)
            return out

        def add_grid(x2d, B, C, H, W):
            idx = torch.arange(C * H * W, device=dev, dtype=dtype).reshape(1, C, H, W)
            x2d += idx
            return x2d

        if self.dim == 0:
            x3 = cs(x2d, B, C, H, W, 0)
            out = torch.empty_like(x3)
            out[:, 0, :, :] = x3[:, 0, :, :]
            for n in range(1, B):
                out[n, :, :, :] = out[n - 1, :, :, :] + x2d[n, :, :, :]
            return add_grid(out.reshape(B, C, H, W), B, C, H, W)

        elif self.dim == 1:
            return add_grid(cs(x2d, B, C, H, W, 0), B, C, H, W)

        elif self.dim == 2:
            x4 = x2d.reshape(B, C, H, W)
            xs = x4.permute(0, 1, 3, 2).reshape(B * C, W, H)
            o2d = cs(xs, B * C, W, H, 1)
            o2d = o2d.reshape(B, C, W, H).permute(0, 1, 3, 2)
            return add_grid(o2d, B, C, H, W)

        else:
            x4 = x2d.reshape(B, C, H, W)
            xs = x4.reshape(B * C * H, W, 1)
            o2d = cs(xs, B * C * H, W, 1, 1)
            o2d = o2d.reshape(B, C, H, W)
            return add_grid(o2d, B, C, H, W)
