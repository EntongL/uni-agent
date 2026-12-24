import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_kernel(x_ptr, out_ptr,
                            B, H, W,
                            NH, NW,
                            BLK_H: tl.constexpr,
                            BLK_W: tl.constexpr):
    # x: [B, H, W]
    # out: [2*B, H, W]
    #   out[b, h, w]   = hs[x[b, h, w]]  for b in [0, B)
    #   out[B+b, h, w] = x[b, h, w]      for b in [0, B)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    stride = B * NH * NW

    for idx in range(pid, 2 * B * NH * NW, stride):
        rem = idx % (NH * NW)
        w_tile = rem % NW
        rem = rem // NW
        h_tile = rem % NH
        b = idx // (NH * NW)

        offs_h = h_tile * BLK_H + tl.arange(0, BLK_H)
        offs_w = w_tile * BLK_W + tl.arange(0, BLK_W)

        mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)

        # input layout [B, H, W]
        in_off = (b * H + offs_h[:, None]) * W + offs_w[None, :]
        x = tl.load(x_ptr + in_off, mask=mask, other=0.0)

        # Hardswish: x * clamp(x + 3, 0, 6) / 6
        hs = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0

        # output layout [2*B, H, W]
        o_off = (b * H + offs_h[:, None]) * W + offs_w[None, :]
        tl.store(out_ptr + o_off, hs, mask=mask)
        tl.store(out_ptr + B * (H * W) + o_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((2 * B, H, W), device=x.device, dtype=x.dtype)

        BLK_H = 16
        BLK_W = 16
        NH = triton.cdiv(H, BLK_H)
        NW = triton.cdiv(W, BLK_W)

        grid = (256,)
        _stack_hardswish_kernel[grid](x, out, B, H, W, NH, NW,
                                      BLK_H=BLK_H, BLK_W=BLK_W)
        return out
