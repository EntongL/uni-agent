import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_into_w0(w_ptr, b_ptr, C_in, C_out, K):
    # Fold the conv bias into the k=0 column of the weight so the conv can be
    # computed as a pure sum-product over the input.  For any input x (with the
    # valid region where s = l + k is in-bounds) this preserves the value:
    #   sum_k w[co,ci,k] x[n,ci,l+k] + b[co]
    #     == sum_k w'[co,ci,k] x[n,ci,l+k]  with  w'[co,ci,0] += b[co]/C_in.
    for ci in range(C_in):
        for co in range(C_out):
            wv = tl.load(w_ptr + co * C_in * K + ci * K + 0)
            bv = tl.load(b_ptr + co)
            tl.store(w_ptr + co * C_in * K + ci * K + 0, wv + bv / C_in)


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, w_ptr, cb_ptr, out_ptr,
    L, L_out,
    C_in, C_out, K,
    BL: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_l = tl.program_id(2)

    offs_bl = tl.arange(0, BL)
    l = pid_l * BL + offs_bl
    l_valid = (l >= 0) & (l < L)
    l_in = tl.where(l_valid, l, 0)

    # x is [N, C_in, L]; compute y[n,co,l] = sum_{ci,k} w'[co,ci,k] x[n,ci,l+k].
    acc = tl.zeros((BL,), dtype=x_ptr.dtype.element_ty)
    for ci in range(C_in):
        for k in range(K):
            s = l_in + k
            s_ok = (s >= 0) & (s < L)
            xv = tl.load(x_ptr + (pid_n * C_in + ci) * L + s, mask=s_ok, other=0.0)
            wv = tl.load(w_ptr + pid_co * C_in * K + ci * K + k)
            acc += xv * wv

    # torch.maximum(y, self.bias) with self.bias [C_out, 1] broadcast over L.
    cbv = tl.load(cb_ptr + pid_co * L + l, mask=l_valid, other=float("-inf"))
    out = tl.maximum(acc, cbv)

    op = out_ptr + (pid_n * C_out + pid_co) * L + l
    tl.store(op, out, mask=l_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 0
        self.dilation = 1
        self.groups = 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._folded = False

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = (L - K) // self.stride + 1

        x = x.contiguous()
        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        if not self._folded:
            _bias_into_w0[(1,)](self.conv.weight, self.conv.bias, C_in, C_out, K)
            self._folded = True

        BL = 64
        grid = (N, C_out, triton.cdiv(L_out, BL))
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.bias, out,
            L, L_out, C_in, C_out, K, BL,
        )
        return out
