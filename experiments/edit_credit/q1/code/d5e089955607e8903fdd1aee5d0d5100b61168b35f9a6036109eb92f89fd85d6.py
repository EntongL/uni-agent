import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    H,
    W,
    in_channels: tl.constexpr,
    out_channels: tl.constexpr,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    OC_BLOCK: tl.constexpr,
    BLOCK_W: tl.constexpr,
    OW_BLOCKS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_sp = tl.program_id(2)

    pid_oh = pid_sp // OW_BLOCKS
    pid_ow = pid_sp % OW_BLOCKS

    oc = pid_oc * OC_BLOCK + tl.arange(0, OC_BLOCK)
    ow = pid_ow * BLOCK_W + tl.arange(0, BLOCK_W)
    oh = pid_oh
    valid_oc = oc < out_channels
    valid_ow = ow < W_out

    iw = ow * stride - padding
    ih = oh * stride - padding

    K2 = kernel_size * kernel_size
    acc = tl.zeros((OC_BLOCK, BLOCK_W), dtype=tl.float32)
    for c in range(0, in_channels):
        for kh in range(0, kernel_size):
            for kw in range(0, kernel_size):
                sh = ih + kh * dilation
                sw = iw + kw * dilation
                inb = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
                xoff = (
                    pid_n * in_channels * H * W
                    + c * H * W
                    + sh * W
                    + sw
                )
                xv = tl.load(
                    x_ptr + xoff,
                    mask=inb,
                    other=0.0,
                ).to(tl.float32)
                woff = (
                    oc[:, None] * in_channels * K2
                    + c * K2
                    + kh * kernel_size
                    + kw
                )
                wv = tl.load(
                    w_ptr + woff,
                    mask=valid_oc[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(wv * xv[None, :], axis=0)

    bias = tl.load(b_ptr + oc, mask=valid_oc, other=0.0).to(tl.float32)
    v = acc + bias[:, None]

    # softplus: log(1 + exp(v)), numerically stable split
    sp = tl.where(
        v > 0.0,
        v + tl.log(1.0 + tl.exp(-v)),
        tl.log(1.0 + tl.exp(v)),
    )

    ooff = (
        pid_n * out_channels * H_out * W_out
        + oc[:, None] * H_out * W_out
        + oh * W_out
        + ow[None, :]
    )
    tl.store(
        out_ptr + ooff,
        sp.to(out_ptr.dtype.element_ty),
        mask=valid_oc[:, None] & valid_ow[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        weight = torch.empty(
            out_channels, in_channels, kernel_size, kernel_size, dtype=torch.float32
        )
        nn.init.kaiming_uniform_(weight, a=5 ** 0.5)
        fan_in = in_channels * kernel_size * kernel_size
        bound = (1.0 / fan_in) ** 0.5
        bias = torch.empty(out_channels, dtype=torch.float32)
        nn.init.uniform_(bias, -bound, bound)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def forward(self, x):
        device = x.device
        dtype = x.dtype
        N, C, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        d = self.dilation
        H_out = (H + 2 * p - d * (k - 1) - 1) // s + 1
        W_out = (W + 2 * p - d * (k - 1) - 1) // s + 1
        out = torch.empty(
            N, self.out_channels, H_out, W_out, device=device, dtype=dtype
        )
        w = self.weight
        b = self.bias
        if w.device != device:
            w = w.to(device)
            b = b.to(device)
        x = x.contiguous()
        OC_BLOCK = triton.next_power_of_2(self.out_channels)
        if OC_BLOCK < 8:
            OC_BLOCK = 8
        BLOCK_W = 32
        OW_BLOCKS = triton.cdiv(W_out, BLOCK_W)
        grid = (
            N,
            triton.cdiv(self.out_channels, OC_BLOCK),
            H_out * OW_BLOCKS,
        )
        _conv2d_softplus_kernel[grid](
            x,
            w,
            b,
            out,
            H,
            W,
            in_channels=C,
            out_channels=self.out_channels,
            kernel_size=k,
            stride=s,
            padding=p,
            dilation=d,
            H_out=H_out,
            W_out=W_out,
            OC_BLOCK=OC_BLOCK,
            BLOCK_W=BLOCK_W,
            OW_BLOCKS=OW_BLOCKS,
        )
        return out
