import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(X, OUT, NCHW, C, H, W,
                TILE_C, TILE_H, TILE_W,
                MODE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_c = pid_c * TILE_C + tl.arange(0, TILE_C)
    offs_h = pid_h * TILE_H + tl.arange(0, TILE_H)
    offs_w = pid_w * TILE_W + tl.arange(0, TILE_W)

    if MODE == 0:
        stride_c = H * W
        stride_h = W
    else:
        stride_c = H
        stride_h = 1

    base = pid_n * NCHW
    c_off = offs_c[:, None, None] * stride_c
    h_off = offs_h[None, :, None] * stride_h
    w_off = offs_w[None, None, :]
    mask = (offs_c[:, None, None] < C) & (offs_h[None, :, None] < H) & (offs_w[None, None, :] < W)

    val = tl.load(X + base + c_off + h_off + w_off, mask=mask, other=0.0)
    cs = tl.cumsum(val, 0)
    gridv = offs_c[:, None, None] * H * W + offs_h[None, :, None] * W + offs_w[None, None, :]
    res = cs + gridv.to(val.dtype)
    tl.store(OUT + base + c_off + h_off + w_off, res, mask=mask)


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
            TILE_C, TILE_H, TILE_W = 4, 4, 4
            grid = (B, triton.cdiv(C, TILE_C), triton.cdiv(H, TILE_H), triton.cdiv(W, TILE_W))
            _fwd_kernel[grid](x2d, out,
                              C * H * W, C, H, W,
                              TILE_C, TILE_H, TILE_W,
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
