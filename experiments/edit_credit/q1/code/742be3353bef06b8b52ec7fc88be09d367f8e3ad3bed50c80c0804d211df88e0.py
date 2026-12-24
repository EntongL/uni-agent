import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, start, end, step, BL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BL + tl.arange(0, BL)
    n = (end - start) // step
    mask = offs < n
    tl.store(out_ptr + offs, start + offs * step, mask=mask)


@triton.jit
def _unfold_kernel(
    inp_ptr, out_ptr,
    B, C, H, W,
    kH, kW, stride_h, stride_w, padding,
    L,
    BL: tl.constexpr, BC: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    l_off = (pid_l * BL + tl.arange(0, BL))[None, :]  # (1, BL)
    c_off = (pid_c * BC + tl.arange(0, BC))[:, None]  # (BC, 1)

    lmask = l_off < L
    cmask = c_off < C
    lm = lmask & cmask  # (BC, BL) broadcast

    Hout = (H + 2 * padding - kH) // stride_h + 1
    Wout = (W + 2 * padding - kW) // stride_w + 1

    oh = l_off // Wout
    ow = l_off - oh * Wout
    ih = oh * stride_h - padding
    iw = ow * stride_w - padding

    c0 = c_off // (kH * kW)
    rem = c_off - c0 * (kH * kW)
    kh = rem // kW
    kw = rem - kh * kW

    src_h = ih + kh
    src_w = iw + kw
    src_c = c0

    hmask = (src_h >= 0) & (src_h < H)
    wmask = (src_w >= 0) & (src_w < W)
    cmask2 = (src_c >= 0) & (src_c < C)
    valid = lm & hmask & wmask & cmask2

    # input flat index: ((b*C + c)*H + h)*W + w
    idx = ((pid_b * C + src_c) * H + src_h) * W + src_w
    val = tl.load(inp_ptr + idx, mask=valid, other=0.0)

    # out flat index: ((b*L + l)*C*kH*kW + c)
    idx_o = ((pid_b * L + l_off) * (C * kH * kW) + c_off)
    tl.store(out_ptr + idx_o, val, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        dev = input_tensor.device
        dt = input_tensor.dtype

        # torch.arange(start, end, step) computed in Triton.
        n = max(0, (end - start) // step)
        x = torch.empty((n,), dtype=dt, device=dev)
        if n > 0:
            BL = 32
            _arange_kernel[(triton.cdiv(n, BL),)](x, start, end, step, BL=BL)

        # F.unfold(input_tensor, kernel_size, stride, padding) computed in Triton.
        B, C, H, W = input_tensor.shape
        kH = kW = self.kernel_size
        stride_h = stride_w = self.stride
        padding = self.padding

        Hout = (H + 2 * padding - kH) // stride_h + 1
        Wout = (W + 2 * padding - kW) // stride_w + 1
        L = Hout * Wout

        out = torch.empty((B, C * kH * kW, L), dtype=dt, device=dev)
        BL = 32
        BC = 8
        grid = (triton.cdiv(L, BL), triton.cdiv(C * kH * kW, BC), B)
        _unfold_kernel[grid](
            input_tensor, out,
            B, C, H, W,
            kH, kW, stride_h, stride_w, padding,
            L,
            BL, BC,
        )

        # The reference computes x = torch.arange(...) and then rebinds x to the
        # unfold result, returning [arange, unfold] (two values).  Return the
        # same ordered list of tensors so both models share an identical return
        # structure and the harness elementwise check is well-defined.
        return [x, out]
