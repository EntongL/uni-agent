import torch
import torch.nn as nn
import triton
import triton.language as tl

_SELU_SCALE: tl.constexpr = tl.constexpr(1.0507009873554804934193349852946)
_SELU_ALPHA: tl.constexpr = tl.constexpr(1.6732632423543772884934427929951)


@triton.jit
def _bilinear_selu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    S, I, O,
    W_rowstride,
    W_is_tr_stride,
    W_ij_stride,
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
    i_mask = i_offs < I
    j_mask = j_offs < I

    xi = tl.load(X_ptr + pid_n * I + i_offs, mask=i_mask, other=0.0)   # (BLOCK_I,)
    xj = tl.load(X_ptr + pid_n * I + j_offs, mask=j_mask, other=0.0)   # (BLOCK_J,)

    po = o_offs[:, None, None] * W_rowstride
    pi = i_offs[None, :, None] * W_is_tr_stride
    pj = j_offs[None, None, :] * W_ij_stride
    W_ptrs = W_ptr + po + pi + pj

    load_mask = o_mask[:, None, None] & i_mask[None, :, None] & j_mask[None, None, :]
    wblk = tl.load(W_ptrs, mask=load_mask, other=0.0)                 # (BLOCK_O, BLOCK_I, BLOCK_J)

    wtemp = tl.sum(wblk * xj[None, None, :], axis=2)                  # (BLOCK_O, BLOCK_I)
    acc = tl.sum(wtemp * xi[None, :], axis=1)                         # (BLOCK_O,)

    bias = tl.load(B_ptr + o_offs, mask=o_mask, other=0.0)
    acc = acc + bias

    pos = tl.maximum(acc, 0.0)
    mneg = tl.minimum(acc, 0.0)
    selu = _SELU_SCALE * (pos + _SELU_ALPHA * (tl.exp(mneg) - 1.0))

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

        w_str_o = W.stride(0)
        w_str_i = W.stride(1)
        w_str_j = W.stride(2)

        BLOCK_I = triton.next_power_of_2(I)
        BLOCK_J = triton.next_power_of_2(I)
        # Keep the materialised (BLOCK_O, BLOCK_I, BLOCK_J) weight tile small so the
        # Ascend/BiSheng uniform-data buffer does not overflow.
        budget_elems = 8192
        max_block_o_by_elems = max(1, budget_elems // (BLOCK_I * BLOCK_J))
        BLOCK_O = triton.next_power_of_2(min(max_block_o_by_elems, triton.next_power_of_2(O)))
        if BLOCK_O < 1:
            BLOCK_O = 1

        grid = (S, triton.cdiv(O, BLOCK_O))
        _bilinear_selu_kernel[grid](
            x, W, B, out,
            S, I, O,
            w_str_o, w_str_i, w_str_j,
            BLOCK_O=BLOCK_O, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
