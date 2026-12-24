import torch
import torch.nn as nn
import triton
import triton.language as tl

_SELU_SCALE = 1.0507009873554804934193349852946
_SELU_ALPHA = 1.6732632423543772884934427929951


@triton.jit
def _bilinear_selu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    S, I, O,
    W_rowstride,   # O*I*I element stride between consecutive o (== I*I contiguous)
    W_is_tr_stride,  # element stride of i dim
    W_ij_stride,   # element stride of j dim
    BLOCK_O: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)

    o0 = pid_o * BLOCK_O
    o_offs = o0 + tl.arange(0, BLOCK_O)
    i_offs = tl.arange(0, BLOCK_I)
    j_offs = tl.arange(0, BLOCK_J)

    o_mask = o_offs < O

    # x_n vectors: length I (== BLOCK_I here since I is a power of two and equals BLOCK_I)
    xi = tl.load(X_ptr + pid_n * I + i_offs)            # (BLOCK_I,)  over i
    xj = tl.load(X_ptr + pid_n * I + j_offs)            # (BLOCK_J,)  over j (same vector)

    # W[o, i, j] element address = o*W_rowstride + i*W_is_tr_stride + j*W_ij_stride
    # Build a (BLOCK_O, BLOCK_I, BLOCK_J) pointer tensor.
    po = o_offs[:, None, None] * W_rowstride
    pi = i_offs[None, :, None] * W_is_tr_stride
    pj = j_offs[None, None, :] * W_ij_stride
    W_ptrs = W_ptr + po + pi + pj

    omask3 = o_mask[:, None, None]
    wblk = tl.load(W_ptrs, mask=omask3, other=0.0)      # (BLOCK_O, BLOCK_I, BLOCK_J)

    # temp[o, i] = sum_j W[o,i,j] * xj[j]
    wtemp = tl.sum(wblk * xj[None, None, :], axis=2)    # (BLOCK_O, BLOCK_I)
    # acc[o] = sum_i temp[o,i] * xi[i]
    acc = tl.sum(wtemp * xi[None, :], axis=1)           # (BLOCK_O,)

    bias = tl.load(B_ptr + o_offs, mask=o_mask, other=0.0)
    acc = acc + bias

    # SELU
    pos = tl.maximum(acc, 0.0)
    mneg = tl.minimum(acc, 0.0)
    selu = _SELU_SCALE * (pos + _SELU_ALPHA * tl.math.expm1(mneg))

    out_ptrs = Out_ptr + pid_n * O + o_offs
    tl.store(out_ptrs, selu, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.bmm = nn.Bilinear(in_features, in_features, out_features)
        self.selu = nn.SELU()
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        S, I = x.shape
        O = self._out_features
        W = self.bmm.weight            # (O, I, I)
        B = self.bmm.bias              # (O,)

        out = torch.empty((S, O), device=x.device, dtype=x.dtype)

        # Weight strides (in elements). W is (O, I, I) contiguous normally but be robust.
        w_str_o = W.stride(0)
        w_str_i = W.stride(1)
        w_str_j = W.stride(2)

        BLOCK_I = triton.next_power_of_2(I)
        BLOCK_J = triton.next_power_of_2(I)
        BLOCK_O = 64
        if BLOCK_O > O:
            BLOCK_O = triton.next_power_of_2(O)

        grid = (S, triton.cdiv(O, BLOCK_O))
        _bilinear_selu_kernel[grid](
            x, W, B, out,
            S, I, O,
            w_str_o, w_str_i, w_str_j,
            BLOCK_O=BLOCK_O, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
