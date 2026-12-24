import torch
import triton
import triton.language as tl


# Reference operator:
#   x (B, C, T)
#   x = transpose(x, 1, 2)        -> (B, T, C)
#   x = AvgPool1d(kernel, stride, padding)(x)   pools over LAST dim (the C axis here)
#         -> (B, T, O) where O = floor((C + 2*pad - kernel)/stride) + 1
#   x = transpose(x, 1, 2)        -> (B, O, T)
#
# So out[b, o, t] = mean over the valid c of x[b, c, t] where
#   padded window for output o is [o*stride, o*stride + kernel)
#   padded index p maps to original c = p - padding
#   valid c in [0, C):  c_lo = max(o*stride - pad, 0), c_hi = min(o*stride + kernel - pad, C)
#   count(o) = c_hi - c_lo   (AvgPool1d divides by in-bounds element count)


@triton.jit
def _avgpool1d_transpose_kernel(
    X, OUT,                       # X: (B, C, T) contiguous ; OUT: (B, O, T)
    B, C, T, O,
    KERNEL, STRIDE, PAD,
    BLK_T: tl.constexpr,
):
    pid_bo = tl.program_id(0)      # over B * O
    pid_t = tl.program_id(1)       # over ceil(T / BLK_T)

    b = pid_bo // O
    o = pid_bo % O

    t_offs = pid_t * BLK_T + tl.arange(0, BLK_T)
    t_mask = t_offs < T

    lo_padded = o * STRIDE
    hi_padded = lo_padded + KERNEL

    # valid original-c range contributing to this output position
    c_lo = tl.maximum(lo_padded - PAD, 0)
    c_hi = tl.minimum(hi_padded - PAD, C)
    count = c_hi - c_lo            # in-bounds elements (dynamic int)

    acc = tl.zeros((BLK_T,), dtype=OUT.dtype.element_ty)
    for c in tl.range(c_lo, c_hi):
        vals = tl.load(X + (b * C + c) * T + t_offs, mask=t_mask, other=0.0)
        acc += vals.to(OUT.dtype)

    if count > 0:
        acc = acc / count.to(OUT.dtype)
    else:
        acc = tl.zeros((BLK_T,), dtype=OUT.dtype.element_ty)

    tl.store(OUT + (b * O + o) * T + t_offs, acc, mask=t_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        # x: (B, C, T)
        x = x.contiguous()
        B, C, T = x.shape
        C_in = self.in_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding

        # output length of pool applied to a vector of length C_in (with padding)
        O = (C_in + 2 * P - K) // S + 1

        out = torch.empty((B, O, T), device=x.device, dtype=x.dtype)

        BLK_T = 32
        # keep block multiple-friendly but bounded by T
        BLK_T = min(BLK_T, max(1, triton.next_power_of_2(T)))

        grid = (B * O, triton.cdiv(T, BLK_T))
        _avgpool1d_transpose_kernel[grid](
            x, out,
            B, C_in, T, O,
            K, S, P,
            BLK_T=BLK_T,
        )
        return out
