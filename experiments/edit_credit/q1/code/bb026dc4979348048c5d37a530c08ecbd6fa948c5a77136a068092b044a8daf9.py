import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool1d_kernel(
    x_ptr, p_ptr,
    B, Cin, L, Lp,
    BLK_L: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)
    s = (j * L) // Lp
    e = ((j + 1) * L) // Lp
    offs = tl.arange(0, BLK_L)
    mask = (offs >= s) & (offs < e)
    vals = tl.load(x_ptr + (b * Cin + c) * L + offs, mask=mask, other=0.0)
    cnt = tl.sum(tl.where(mask, 1.0, 0.0))
    mean = tl.sum(vals) / cnt
    tl.store(p_ptr + (b * Cin + c) * Lp + j, mean)


@triton.jit
def _conv1d_kernel(
    p_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    B, Cin, Cout, Lp, Lout,
    K: tl.constexpr,
    BLK_C: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    t = tl.program_id(2)
    ic = tl.arange(0, BLK_C)
    k = tl.arange(0, K)
    # Guard the padded ic lanes (ic >= Cin) so no pointer is dereferenced OOB.
    cmask = (ic < Cin)[:, None]
    # weight: w[oc, ic, k] -> (oc*Cin + ic)*K + k, shape (BLK_C, K)
    w = tl.load(w_ptr + (oc * Cin + ic[:, None]) * K + k[None, :], mask=cmask, other=0.0)
    # pool: p[b, ic, t+k] -> (b*Cin + ic)*Lp + (t+k), shape (BLK_C, K)
    pv = tl.load(p_ptr + (b * Cin + ic[:, None]) * Lp + (t + k[None, :]), mask=cmask, other=0.0)
    acc = tl.sum(w * pv)
    cb = tl.load(cb_ptr + oc)
    bias = tl.load(bias_ptr + oc)
    tl.store(out_ptr + (b * Cout + oc) * Lout + t, acc + cb + bias)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, Cin, L = x.shape
        Cout = self.output_channels
        K = self.kernel_size
        Lp = self.pool_length
        Lout = Lp - K + 1
        x = x.contiguous()
        p = torch.empty((B, Cin, Lp), device=x.device, dtype=x.dtype)
        BLK_L = triton.next_power_of_2(L)
        _pool1d_kernel[(B, Cin, Lp)](x, p, B, Cin, L, Lp, BLK_L=BLK_L)
        out = torch.empty((B, Cout, Lout), device=x.device, dtype=x.dtype)
        BLK_C = triton.next_power_of_2(Cin)
        _conv1d_kernel[(B, Cout, Lout)](p, self.conv.weight, self.conv.bias, self.bias, out,
                                        B, Cin, Cout, Lp, Lout, K=K, BLK_C=BLK_C)
        return out
