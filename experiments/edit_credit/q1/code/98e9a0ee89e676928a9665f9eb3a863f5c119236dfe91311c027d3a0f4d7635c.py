import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    inp,
    out,
    C, H, W,
    K, K2,
    Wout, L,
    stride, padding,
    BLOCK: tl.constexpr,
):
    pid_mc = tl.program_id(0)
    pid_l = tl.program_id(1)

    n = pid_mc // (C * K2)
    rem = pid_mc % (C * K2)
    c = rem // K2
    k2k = rem % K2

    kh = k2k // K
    kw = k2k % K

    offs_l = pid_l * BLOCK + tl.arange(0, BLOCK)
    valid = offs_l < L

    row = offs_l // Wout
    col = offs_l % Wout

    src_h = row * stride + kh - padding
    src_w = col * stride + kw - padding

    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W) & valid

    ch = tl.minimum(tl.maximum(src_h, 0), H - 1)
    cw = tl.minimum(tl.maximum(src_w, 0), W - 1)

    src = inp + n * C * H * W + c * H * W + ch * W + cw
    val = tl.load(src, mask=inb, other=0.0)

    out_idx = (n * C + c) * K2 * L + k2k * L + offs_l
    tl.store(out + out_idx, val, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        inp = input_tensor
        N, C, H, W = inp.shape
        K = self.kernel_size
        K2 = K * K
        Hout = (H + 2 * self.padding - K) // self.stride + 1
        Wout = (W + 2 * self.padding - K) // self.stride + 1
        L = Hout * Wout

        out = torch.empty((N, C * K2, L), device=inp.device, dtype=inp.dtype)

        BLOCK = 32
        grid = (N * C * K2, triton.cdiv(L, BLOCK))
        _unfold_kernel[grid](
            inp, out,
            C, H, W,
            K, K2,
            Wout, L,
            self.stride, self.padding,
            BLOCK=BLOCK,
        )
        return out
