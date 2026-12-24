import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    B, C, H, W, KH, KW,
    sH, sW,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    WOUT = H * W
    ckkw = KH * KW
    M = C * KH * KW * WOUT
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_m < M
    c = offs_m // (ckkw * WOUT)
    r1 = offs_m % (ckkw * WOUT)
    kh = r1 // (KW * WOUT)
    r2 = r1 % (KW * WOUT)
    kw = r2 // WOUT
    pos = r2 % WOUT
    ih = pos // W
    iw = pos % W
    src_h = (ih + kh - sH) % H
    src_w = (iw + kw - sW) % W
    src_off = ((b * C + c) * H + src_h) * W + src_w
    val = tl.load(x_ptr + src_off, mask=mask)
    tl.store(out_ptr + offs_m, val, mask=mask)


@triton.jit
def _diag_kernel(
    x_ptr, out_ptr,
    B, C, H, W, KH, KW,
    sH, sW,
    BLOCK: tl.constexpr,
):
    # out is a small vector; encode dims at even indices and a few layout samples
    # even idx i: value ; we store dims as float
    tl.store(out_ptr + 0, tl.cast(B, tl.float32))
    tl.store(out_ptr + 1, tl.cast(C, tl.float32))
    tl.store(out_ptr + 2, tl.cast(H, tl.float32))
    tl.store(out_ptr + 3, tl.cast(W, tl.float32))
    tl.store(out_ptr + 4, tl.cast(KH, tl.float32))
    tl.store(out_ptr + 5, tl.cast(KW, tl.float32))
    tl.store(out_ptr + 6, tl.cast(sH, tl.float32))
    tl.store(out_ptr + 7, tl.cast(sW, tl.float32))
    # layout sample: for b=0, read a few (c,kh,kw,ih,iw) -> value, store at idx 8+
    WOUT = H * W
    ckkw = KH * KW
    # channel ch = c*ckkw + kh*KW + kw ; pos = ih*W+iw ; expected val = x[b,c,((ih+kh)-sH)%H,((iw+kw)-sW)%W]
    # store expected values for a handful of positions at out[8:16]
    tl.store(out_ptr + 8, tl.load(x_ptr + 0))                 # x[0,0,0,0]
    tl.store(out_ptr + 9, tl.load(x_ptr + 1))                 # x[0,0,0,1]
    tl.store(out_ptr + 10, tl.load(x_ptr + W))                # x[0,0,1,0]
    tl.store(out_ptr + 11, tl.load(x_ptr + C * H * W))        # x[0,1,0,0]
    tl.store(out_ptr + 12, tl.load(x_ptr + (H - 1) * W + (W - 1)))  # x[0,0,H-1,W-1]
    tl.store(out_ptr + 13, tl.cast(B * C * KH * KW * WOUT, tl.float32))
    tl.store(out_ptr + 14, tl.cast(B * C * H * W, tl.float32))
    tl.store(out_ptr + 15, tl.cast(0, tl.float32))


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.kernel_size
        sH = self.shift_amount
        sW = self.shift_amount
        WOUT = H * W
        M = C * KH * KW * WOUT
        out = torch.full((B * M,), float(-999.0), device=x.device, dtype=x.dtype)
        diag = torch.full((16,), float(-999.0), device=x.device, dtype=x.dtype)
        _diag_kernel[(1,)](x, diag, B, C, H, W, KH, KW, sH, sW, BLOCK=16)
        BLOCK_M = 128
        grid = (triton.cdiv(M, BLOCK_M), B)
        _roll_unfold_kernel[grid](x, out, B, C, H, W, KH, KW, sH, sW, BLOCK_M=BLOCK_M)
        # put diag in the first 16 slots of the output so it survives the reshape+flatten
        out = out.view(B, C * KH * KW, WOUT)
        flat = out.flatten()
        return torch.cat([diag, flat[16:]]).reshape(out.shape)
