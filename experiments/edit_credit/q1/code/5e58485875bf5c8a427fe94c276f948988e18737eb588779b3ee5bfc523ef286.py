import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neigh_prod_kernel(X, Out, B, C, H, W, n_out_r, n_out_c, L):
    pid = tl.program_id(0)
    n = n_out_c
    j = pid % n
    tmp = pid // n
    i = tmp % n_out_r
    t = tmp // n_out_r
    ch = t % C
    b = t // C
    base = (b * C + ch) * H * W
    x = i - 1
    y = j - 1

    # out[b,c,(i,j)] = prod over (dx,dy) in {-1,0,1}^2 of x[b,c,x+dx,y+dy] (OOB -> 1.0)
    # each factor is a scalar masked load; product via a scalar chain.
    a00 = tl.load(X + base + x * W + y, mask=(x >= 0) & (x < H) & (y >= 0) & (y < W), other=1.0)
    a01 = tl.load(X + base + x * W + y + 1, mask=(x >= 0) & (x < H) & (y + 1 >= 0) & (y + 1 < W), other=1.0)
    a02 = tl.load(X + base + x * W + y + 2, mask=(x >= 0) & (x < H) & (y + 2 >= 0) & (y + 2 < W), other=1.0)
    a10 = tl.load(X + base + (x + 1) * W + y, mask=(x + 1 >= 0) & (x + 1 < H) & (y >= 0) & (y < W), other=1.0)
    a11 = tl.load(X + base + (x + 1) * W + y + 1, mask=(x + 1 >= 0) & (x + 1 < H) & (y + 1 >= 0) & (y + 1 < W), other=1.0)
    a12 = tl.load(X + base + (x + 1) * W + y + 2, mask=(x + 1 >= 0) & (x + 1 < H) & (y + 2 >= 0) & (y + 2 < W), other=1.0)
    a20 = tl.load(X + base + (x + 2) * W + y, mask=(x + 2 >= 0) & (x + 2 < H) & (y >= 0) & (y < W), other=1.0)
    a21 = tl.load(X + base + (x + 2) * W + y + 1, mask=(x + 2 >= 0) & (x + 2 < H) & (y + 1 >= 0) & (y + 1 < W), other=1.0)
    a22 = tl.load(X + base + (x + 2) * W + y + 2, mask=(x + 2 >= 0) & (x + 2 < H) & (y + 2 >= 0) & (y + 2 < W), other=1.0)

    acc = a00 * a01
    acc = acc * a02
    acc = acc * a10
    acc = acc * a11
    acc = acc * a12
    acc = acc * a20
    acc = acc * a21
    acc = acc * a22
    tl.store(Out + pid, acc)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        kR, kC = self.kernel_size
        dR, dC = self.dilation
        pR, pC = self.padding
        sR, sC = self.stride
        n_out_r = (H + 2 * pR - dR * (kR - 1) - 1) // sR + 1
        n_out_c = (W + 2 * pC - dC * (kC - 1) - 1) // sC + 1
        L = n_out_r * n_out_c
        out = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        grid = (B * C * L,)
        _neigh_prod_kernel[grid](x, out, B, C, H, W, n_out_r, n_out_c, L)
        return out
