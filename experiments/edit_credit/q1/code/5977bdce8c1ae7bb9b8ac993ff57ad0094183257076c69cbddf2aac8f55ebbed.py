import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _fmod_pos(a, m):
    # floored positive modulo valid for possibly-negative a, positive m
    r = a % m
    r = tl.where(r < 0, r + m, r)
    return r


@triton.jit
def _roll4d_kernel(x_ptr, out_ptr,
                   C, H, W,
                   eff1, eff2,
                   CHW,                 # C*H*W per n
                   N,
                   BH: tl.constexpr, BW: tl.constexpr,
                   ):
    # grid: (N*C, cdiv(H,BH), cdiv(W,BW))
    pid_nc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    n = pid_nc // C
    c = pid_nc % C

    # output h,w tile
    oh = pid_h * BH + tl.arange(0, BH)
    ow = pid_w * BW + tl.arange(0, BW)

    hmask = oh < H
    wmask = ow < W

    # src on dims (1,2) = (C,H). eff1 shifts C, eff2 shifts H. W untouched.
    # Use floored positive modulo (Triton % truncates toward zero for negatives).
    sc = _fmod_pos(c - eff1, C)
    sh = _fmod_pos(oh - eff2, H)

    mask = hmask[:, None] & wmask[None, :]

    base_dst = out_ptr + n * CHW + c * (H * W)
    base_src = x_ptr + n * CHW + sc * (H * W)

    dst_off = base_dst + oh[:, None] * W + ow[None, :]
    src_off = base_src + sh[:, None] * W + ow[None, :]

    v = tl.load(src_off, mask=mask)
    tl.store(dst_off, v, mask=mask)


# Fixed power-of-2 tile edges (independent of runtime H/W); masking handles tails.
_BH = 64
_BW = 64


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        self.num_modules = len(input_modules)

    def forward(self, x):
        N, C, H, W = x.shape
        s1 = self.shift[0]
        s2 = self.shift[1]
        # dims=(1,2) on NCHW => C and H. roll applied num_modules times.
        eff1 = (self.num_modules * s1) % C
        eff2 = (self.num_modules * s2) % H

        out = torch.empty_like(x)
        x = x.contiguous()
        CHW = C * H * W

        grid = (N * C, triton.cdiv(H, _BH), triton.cdiv(W, _BW))
        _roll4d_kernel[grid](x, out, C, H, W, eff1, eff2, CHW, N, BH=_BH, BW=_BW)
        return out
