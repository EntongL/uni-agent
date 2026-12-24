import torch
import triton
import triton.language as tl


# Reference operator:
#   x (B, C, T)
#   x = transpose(x, 1, 2)                       -> (B, T, C)
#   x = AvgPool1d(kernel, stride, padding)(x)    pools over LAST dim (the C axis here)
#         -> (B, T, O) where O = floor((C + 2*pad - kernel)/stride) + 1
#   x = transpose(x, 1, 2)                       -> (B, O, T)
#
# out[b, o, t] = mean over valid c of x[b, c, t] where
#   padded window for output o is [o*stride, o*stride + kernel)
#   padded index p maps to original c = p - padding
#   valid c in [0, C):  c_lo = max(o*stride - pad, 0), c_hi = min(o*stride + kernel - pad, C)
#   AvgPool1d divides by the in-bounds element count = c_hi - c_lo.


@triton.jit
def _avgpool1d_transpose_kernel(
    X, OUT,                       # X: (B, C, T) contiguous ; OUT: (B, O, T)
    B, C_in, T, O,
    KERNEL, STRIDE, PAD,
    C_BLK: tl.constexpr,          # >= C_in, power of two
    BLK_T: tl.constexpr,
):
    pid_bo = tl.program_id(0)     # over B * O
    pid_t = tl.program_id(1)      # over ceil(T / BLK_T)

    b = pid_bo // O
    o = pid_bo % O

    t_offs = pid_t * BLK_T + tl.arange(0, BLK_T)      # (BLK_T,)
    t_mask = t_offs < T

    c_idx = tl.arange(0, C_BLK)                        # (C_BLK,)

    lo_padded = o * STRIDE
    hi_padded = lo_padded + KERNEL
    c_lo = lo_padded - PAD                             # first valid original c (may be < 0)
    c_hi = hi_padded - PAD                             # one-past last valid original c (may be > C_in)

    # c contributes iff 0 <= c < C_in and c_lo <= c < c_hi
    valid_c = (c_idx >= c_lo) & (c_idx < c_hi) & (c_idx < C_in)   # (C_BLK,)

    # gather tile (C_BLK, BLK_T): X[b, c, t]
    ptr = X + (b * C_in + c_idx[:, None]) * T + t_offs[None, :]   # (C_BLK, BLK_T)
    mask2d = valid_c[:, None] & t_mask[None, :]
    vals = tl.load(ptr, mask=mask2d, other=0.0).to(OUT.dtype)

    acc = tl.sum(vals, axis=0)                            # (BLK_T,)
    cnt_b = tl.sum(valid_c.to(tl.int32))                  # scalar count of valid c

    if cnt_b > 0:
        res = acc / cnt_b.to(OUT.dtype)
    else:
        res = tl.zeros((BLK_T,), dtype=OUT.dtype.element_ty)

    tl.store(OUT + (b * O + o) * T + t_offs, res, mask=t_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        C_in = self.in_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding

        O = (C_in + 2 * P - K) // S + 1

        out = torch.empty((B, O, T), device=x.device, dtype=x.dtype)

        C_BLK = triton.next_power_of_2(max(1, C_in))
        BLK_T = 32
        BLK_T = min(BLK_T, triton.next_power_of_2(T))

        grid = (B * O, triton.cdiv(T, BLK_T))
        _avgpool1d_transpose_kernel[grid](
            x, out,
            B, C_in, T, O,
            K, S, P,
            C_BLK=C_BLK,
            BLK_T=BLK_T,
        )
        return out
