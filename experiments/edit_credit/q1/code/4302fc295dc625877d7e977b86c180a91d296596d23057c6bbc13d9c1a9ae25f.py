import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    inp,
    out,
    C, H, W,
    K, K2K,
    Wout, L,
    stride, padding,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offs < C * K2K * L

    m = offs // L
    l = offs % L

    n = m // C
    c = m % C

    k2k = l // K2K
    rem = l % K2K
    kh = rem // K
    kw = rem % K

    row = l // Wout
    col = l % Wout

    src_h = row * stride + kh - padding
    src_w = col * stride + kw - padding

    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W) & valid

    ch = tl.minimum(tl.maximum(src_h, 0), H - 1)
    cw = tl.minimum(tl.maximum(src_w, 0), W - 1)

    src = inp + n * C * H * W + c * H * W + ch * W + cw
    val = tl.load(src, mask=inb, other=0.0)

    out_idx = ((n * C + c) * K2K + k2k) * L + l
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
        K2K = K * K * K
        Hout = (H + 2 * self.padding - K) // self.stride + 1
        Wout = (W + 2 * self.padding - K) // self.stride + 1
        L = Hout * Wout

        out = torch.empty((N, C * K2, L), device=inp.device, dtype=inp.dtype)

        total = N * C * K2K * L
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _unfold_kernel[grid](
            inp, out,
            C, H, W,
            K, K2K,
            Wout, L,
            self.stride, self.padding,
            BLOCK=BLOCK,
        )
        return out
