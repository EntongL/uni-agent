import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, L, OC, K,
    stride, padding, dilation, groups,
    BLOCK_L: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # grid: (num_l_blocks, num_oc_blocks, N)
    pid_l = tl.program_id(0)
    pid_oc = tl.program_id(1)
    n = tl.program_id(2)

    l0 = pid_l * BLOCK_L
    l_offs = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L

    oc0 = pid_oc * BLOCK_OC
    oc_offs = oc0 + tl.arange(0, BLOCK_OC)
    oc_mask = oc_offs < OC

    # group index for this output-channel tile (all OC in a group)
    ocg = OC // groups
    og0 = oc0 // ocg

    # input channel group offset
    c_in = C // groups
    cin_offs = og0 * c_in + tl.arange(0, BLOCK_C)

    # output tile accumulator [BLOCK_L, BLOCK_OC]
    acc = tl.zeros((BLOCK_L, BLOCK_OC), dtype=tl.float32)

    for k in range(0, K):
        # gather input rows: for output pos l, input pos = l*stride - padding + k*dilation
        pos = l_offs * stride - padding + k * dilation
        # input x shape: [N, C, L]
        x_idx = n * C * L + cin_offs[None, :] * L + pos[:, None]
        x_mask = (l_mask[:, None] & (pos >= 0) & (pos < L)) & (cin_offs[None, :] < c_in)
        x_tile = tl.load(x_ptr + x_idx, mask=x_mask, other=0.0)  # [BLOCK_L, BLOCK_C]

        # weight w shape: [OC, c_in, K]; slice k -> [OC, c_in]
        w_idx = oc_offs[:, None] * (c_in * K) + cin_offs[None, :] * K + k
        w_mask = (oc_mask[:, None]) & (cin_offs[None, :] < c_in)
        w_tile = tl.load(w_ptr + w_idx, mask=w_mask, other=0.0)  # [BLOCK_OC, BLOCK_C]

        acc += tl.dot(x_tile, tl.trans(w_tile))

    if HAS_BIAS:
        b_idx = n * OC + oc_offs
        b_tile = tl.load(b_ptr + b_idx, mask=oc_mask, other=0.0)  # [BLOCK_OC]
        acc += b_tile[None, :]

    # torch.round = banker's rounding (half to even)
    f = tl.floor(acc)
    r = acc - f
    lower = tl.where(r > 0.5, f + 1.0, f)
    upper = tl.where(r < 0.5, f, f + 1.0)
    out = tl.where((r == 0.5) & ((f.to(tl.int32) & 1) == 0), lower, upper)
    out_idx = n * (OC * L) + oc_offs[None, :] * L + l_offs[:, None]
    out_mask = l_mask[:, None] & oc_mask[None, :]
    tl.store(out_ptr + out_idx, out.to(out_ptr.dtype.element_ty), mask=out_mask)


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

        out = torch.empty((N, OC, L_out), device=x.device, dtype=x.dtype)

        BLOCK_L = 32
        BLOCK_OC = 32
        BLOCK_C = 32
        BLOCK_K = 16

        num_l_blocks = (L_out + BLOCK_L - 1) // BLOCK_L
        num_oc_blocks = (OC + BLOCK_OC - 1) // BLOCK_OC
        grid = (num_l_blocks, num_oc_blocks, N)

        _conv1d_kernel[grid](
            x, weight, bias, out,
            N, C, L_out, OC, self.kernel_size,
            self.stride, self.padding, self.dilation, self.groups,
            BLOCK_L=BLOCK_L, BLOCK_OC=BLOCK_OC, BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
            num_warps=4,
        )
        return out
