import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, L, OC,
    stride, padding, dilation, groups,
    K: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # grid: (num_l_blocks, OC, N)
    pid_l = tl.program_id(0)
    oc = tl.program_id(1)
    n = tl.program_id(2)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L

    c_in = C // groups
    ocg = OC // groups
    g = oc // ocg
    oc_in_g = oc - g * ocg

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for c in range(0, c_in):
        ci = g * c_in + c
        for k in range(0, K):
            # PyTorch Conv1d weight layout is (OC, C_in, K): w[oc][c][k].
            # The input position for tap k is (l - padding) - k * dilation.
            ip = l_offs * stride - padding - k * dilation
            valid = (ip >= 0) & (ip < L)
            xv = tl.load(x_ptr + n * C * L + ci * L + ip, mask=valid, other=0.0)
            wv = tl.load(w_ptr + (oc_in_g * c_in + c) * K + k)
            acc += xv * wv

    if HAS_BIAS:
        acc += tl.load(b_ptr + oc)

    # torch.round = banker's rounding (half to even)
    f = tl.floor(acc)
    r = acc - f
    lower = tl.where(r > 0.5, f + 1.0, f)
    upper = tl.where(r < 0.5, f, f + 1.0)
    # at r == 0.5, round to the EVEN integer: rounded value is f+1, which is
    # even when ((f + 1) & 1) == 0
    rounded = tl.where((r == 0.5) & (((f + 1).to(tl.int32) & 1) == 0), lower, upper)

    out_idx = n * (OC * L) + oc * L + l_offs
    tl.store(out_ptr + out_idx, rounded.to(out_ptr.dtype.element_ty), mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.has_bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias,
        )

    def forward(self, x):
        weight = self.conv1d.weight
        bias = self.conv1d.bias
        N, C, L_in = x.shape
        L_out = (L_in + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        OC = self.out_channels

        out = x.new_empty((N, OC, L_out))

        BLOCK_L = 8
        num_l_blocks = (L_out + BLOCK_L - 1) // BLOCK_L
        grid = (num_l_blocks, OC, N)

        _conv1d_kernel[grid](
            x, weight, bias, out,
            C, L_out, OC,
            self.stride, self.padding, self.dilation, self.groups,
            K=self.kernel_size,
            BLOCK_L=BLOCK_L,
            HAS_BIAS=self.has_bias,
            num_warps=1,
        )
        return out
