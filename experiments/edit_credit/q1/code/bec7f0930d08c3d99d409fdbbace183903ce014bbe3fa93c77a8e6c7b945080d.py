import torch
import torch.nn as nn
import triton
import triton.language as tl


# F.unfold (im2col).  Reference:
#     out = F.unfold(input_tensor, kernel_size=K, stride=S, padding=P)
# with input (B, C, H, W) -> out (B, C*Hout*Wout, K*K), where
#     Hout = (H + 2P - K)//S + 1,  Wout = (W + 2P - K)//S + 1
# and (flattened)
#     out[b, m, kk] = input[b, c, oh*S + kh - P, ow*S + kw - P]
#   m  = c*Hout*Wout + oh*Wout + ow,   kk = kh*K + kw
#   (out-of-bounds source reads are zero, matching torch's zero padding.)
#
# This is a pure gather.  We build it with a 1-D flat layout: one program per
# (b, oh, ow) window gathers all (c, kh, kw) elements into a contiguous block
# of the output.  No 2-D tensors and no in-kernel broadcast are used (the
# toolkit rejects non-trivial implicit broadcast of wide windows), and every
# index is a scalar / 1-D expression.
@triton.jit
def _unfold_kernel(
    inp_ptr,      # *fp : (B, C, H, W)
    out_ptr,      # *fp : (B, C*Hout*Wout, K*K)
    B, C, H, W,
    S, P,
    Hout, Wout,
    K: tl.constexpr,
    K2: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    # (b, oh, ow)
    b = pid // (Hout * Wout)
    r = pid % (Hout * Wout)
    oh = r // Wout
    ow = r % Wout

    # base offset (element index) of this window's first output element
    base = b * (C * Hout * Wout * K2) + (oh * Wout + ow) * K2

    kh = tl.arange(0, K)
    kw = tl.arange(0, K)
    kk = kh * K + kw            # (K,)

    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)   # (BLOCK_C,)
        ch = c * H + oh * S - P          # source row per channel  (BLOCK_C,)
        cw = ow * S - P                  # base source col         scalar
        valid_c = (ch >= 0) & (ch < H)   # (BLOCK_C,)

        for kh0 in range(0, K):
            for kw0 in range(0, K):
                row = ch + kh0           # (BLOCK_C,)
                col = cw + kw0           # scalar
                ok = valid_c & (col >= 0) & (col < W)   # (BLOCK_C,)
                val = tl.load(inp_ptr + (b * C + c) * H * W + row * W + col,
                              mask=ok, other=0.0)
                kkpos = kh0 * K + kw0
                tl.store(out_ptr + base + (c * Hout + oh) * K2 + kkpos, val,
                         mask=ok)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        B, C, H, W = input_tensor.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Hout = (H + 2 * P - K) // S + 1
        Wout = (W + 2 * P - K) // S + 1
        nout = C * Hout * Wout
        K2 = K * K
        out = torch.empty((B, nout, K2), dtype=input_tensor.dtype,
                          device=input_tensor.device)

        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * Hout * Wout,)
        _unfold_kernel[grid](
            input_tensor, out,
            B, C, H, W, S, P, Hout, Wout,
            K=K, K2=K2, BLOCK_C=BLOCK_C,
        )
        return out
