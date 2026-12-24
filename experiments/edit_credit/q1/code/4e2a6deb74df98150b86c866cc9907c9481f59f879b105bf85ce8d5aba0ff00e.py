import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(X, OUT, NCHW, C, H, W,
                TILE_CH, TILE_W,
                MODE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_w = tl.program_id(2)

    if MODE == 0:
        stride_c = H * W
        stride_h = W
    else:
        stride_c = H
        stride_h = 1

    CH = C * H
    offs_ch = pid_ch * TILE_CH + tl.arange(0, TILE_CH)
    offs_w = pid_w * TILE_W + tl.arange(0, TILE_W)

    chmask = offs_ch < CH
    wmask = offs_w < W
    mask2 = chmask[:, None] & wmask[None, :]

    base = pid_n * NCHW
    if MODE == 0:
        col_off = offs_ch[:, None] * W + offs_w[None, :]
        gridv = offs_ch[:, None] * W + offs_w[None, :]
    else:
        col_off = offs_ch[:, None] + offs_w[None, :]
        gridv = offs_ch[:, None] * W + offs_w[None, :]

    acc = tl.zeros((TILE_CH, TILE_W), dtype=X.dtype.element_ty)
    for c in range(0, C):
        row_base = base + c * stride_c
        xrow = tl.load(X + row_base + col_off, mask=mask2, other=0.0)
        acc += xrow
        tl.store(OUT + row_base + col_off, acc + gridv.to(X.dtype.element_ty), mask=mask2)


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
            TILE_CH, TILE_W = 4, 4
            grid = (B, triton.cdiv(CH, TILE_CH), triton.cdiv(W, TILE_W))
            _fwd_kernel[grid](x2d, out,
                              C * H * W, C, H, W,
                              TILE_CH, TILE_W,
                              MODE=MODE)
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
