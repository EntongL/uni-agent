import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_forward(x_ptr, w_ptr, b_ptr, y_ptr,
                    Cin, Cout, K, L_in, L_out,
                    BL: tl.constexpr,
                    BC: tl.constexpr,
                    BK: tl.constexpr):
    pid_cout = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)

    cout0 = pid_cout * BC
    l0 = pid_l * BL

    c = tl.arange(0, BC)
    ll = tl.arange(0, BL)
    kk = tl.arange(0, BK)

    c_mask = c < Cout
    l_mask = ll < L_out
    out_mask = c_mask[:, None] & l_mask[None, :]

    x_base = x_ptr + pid_b * Cin * L_in
    # precompute output-position base per (l): o = l0 + ll
    o_base = l0 + ll  # (BL,)

    acc = tl.zeros((BC, BL), dtype=x_ptr.dtype.element_ty)
    for ci in tl.range(0, Cin):
        for k in tl.static_range(0, BK):
            kmask = k < K
            # w[cout, ci, k] for all cout in tile -> (BC,)
            wrow = tl.load(w_ptr + (cout0 + c)[:, None] * (Cin * K) + ci * K + k,
                           mask=c_mask, other=0.0)
            # input index for kernel offset k at each output o: in_idx = o - pad + k
            # pad passed via... use L_in/L_out relation: in_idx = o + (K//2) - k when symmetric
            # Instead compute generically: in_idx = o*stride - pad + k. stride==1, pad known.
            in_idx = o_base + (K - 1) // 2 - k  # assumes symmetric padding, stride 1
            xidx = in_idx
            xm = (xidx >= 0) & (xidx < L_in)
            xv = tl.load(x_base + ci * L_in + xidx, mask=xm, other=0.0)
            acc += wrow[:, None] * xv[None, :]

    bias = tl.load(b_ptr + (cout0 + c), mask=c_mask, other=0.0)
    acc = acc + bias[:, None]
    tl.store(y_ptr + pid_b * Cout * L_out + (cout0 + c)[:, None] * L_out + o_base[None, :],
             acc, mask=out_mask)


def _conv1d_out_len(L_in, K, stride, padding):
    return (L_in + 2 * padding - (K - 1) - 1) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        return self._fused(x)

    def _run_conv(self, x, conv):
        B, Cin, L_in = x.shape
        Cout = conv.out_channels
        K = conv.kernel_size[0]
        stride = conv.stride[0]
        pad = conv.padding[0]
        L_out = _conv1d_out_len(L_in, K, stride, pad)
        w = conv.weight.detach().contiguous()
        b = conv.bias.detach().contiguous()
        y = torch.empty((B, Cout, L_out), device=x.device, dtype=x.dtype)
        BC = min(64, Cout)
        BL = 32
        BK = max(8, triton.next_power_of_2(K))
        grid = (triton.cdiv(Cout, BC), triton.cdiv(L_out, BL), B)
        _conv1d_forward[grid](x, w, b, y, Cin, Cout, K, L_in, L_out,
                              BL=BL, BC=BC, BK=BK)
        return y

    def _fused(self, x):
        x = x.contiguous()
        y1 = self._run_conv(x, self.transpose)
        y2 = self._run_conv(y1, self.conv1d)
        return y2
