import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    inp,
    out,
    N, C, H, W,
    K, K2, K2K,
    Hout, Wout, L,
    stride, padding,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_l = tl.program_id(1)

    base_c = pid_c * BLOCK_C
    base_l = pid_l * BLOCK_L

    offs_c = base_c + tl.arange(0, BLOCK_C)
    offs_l = base_l + tl.arange(0, BLOCK_L)

    k2k = offs_l // K2K
    rem = offs_l % K2K
    kh = rem // K
    kw = rem % K

    l_out = offs_l % L
    row = l_out // Wout
    col = l_out % Wout

    n = (base_c + tl.arange(0, 1)) // C
    c = offs_c % C

    src_h = row * stride + kh - padding
    src_w = col * stride + kw - padding

    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
    src = tl.where(inb, inp + n * C * H * W + c * H * W + src_h * W + src_w, inp)

    val = tl.load(src)
    val = tl.where(inb, val, 0.0)

    # output flat index: ((n*C + c)*K2K + k2k)*L + l_out
    out_idx = ((n * C + c) * K2K + k2k) * L + l_out
    tl.store(out + out_idx, val)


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

        BLOCK_C = 1
        BLOCK_L = 32
        grid = (N * C, triton.cdiv(L, BLOCK_L))
        _unfold_kernel[grid](
            inp, out,
            N, C, H, W,
            K, K2, K2K,
            Hout, Wout, L,
            self.stride, self.padding,
            BLOCK_C=BLOCK_C,
            BLOCK_L=BLOCK_L,
        )
        return out
