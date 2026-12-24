import torch
import torch.nn as nn
import triton
import triton.language as tl


# F.unfold (im2col): output[b, c * Hout + oh, kk] =
#     input[b, c, oh * stride + kh - padding, ow * stride + kw - padding]
# where kk = kh * K + kw.  Out-of-bounds (negative index, or >= H/W) reads are
# zero, matching PyTorch's zero padding.  A single Triton kernel does the whole
# gather; each program owns one (b, oh, ow) window and gathers all (c, kh, kw).
#
# K is a tl.constexpr (kernel size is fixed per model), so every scalar
# expression involving K (e.g. kh*K, kidx//K) is resolved as a python constant
# and yields a plain 1-D index vector of the correct length.  The only real
# tensor operand is kidx = arange(0, K2) with K2 = K*K.  This avoids Triton's
# implicit broadcast of a scalar operand up to a vector length, which the
# toolkit rejects ("Cannot make_shape_compatible").
@triton.jit
def _unfold_kernel(
    inp_ptr,      # *fp : (B, C, H, W)
    out_ptr,      # *fp : (B, C * Hout * Wout, K * K)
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

    # row base of this (b, oh, ow) window in the output tensor
    base = b * (C * Hout * Wout * K2) + (oh * Wout + ow) * K2

    # (kh, kw) index grid, flattened to kk = kh * K + kw
    kidx = tl.arange(0, K2)
    kh = kidx // K
    kw = kidx % K
    kk = kidx

    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        ch = tl.broadcast_to(c[:, None], (BLOCK_C, K2))
        ohh = tl.broadcast_to(oh, (BLOCK_C, K2))
        oww = tl.broadcast_to(ow, (BLOCK_C, K2))

        # source (row, col) in the input feature map for this (c, kh, kw)
        src_row = ohh * S + kh - P
        src_col = oww * S + kw - P
        valid = (src_row >= 0) & (src_row < H) & (src_col >= 0) & (src_col < W)

        val = tl.load(inp_ptr + ((b * C + ch) * H + src_row) * W + src_col,
                      mask=valid, other=0.0)

        # destination: out[b, c*Hout + oh, kk] with kk = kh*K + kw
        dst = base + (c * Hout + oh) * K2 + kk[None, :]
        tl.store(out_ptr + dst, val, mask=valid)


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
