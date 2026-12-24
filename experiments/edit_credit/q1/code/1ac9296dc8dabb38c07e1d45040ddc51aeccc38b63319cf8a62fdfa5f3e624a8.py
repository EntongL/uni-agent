import torch
import triton
import triton.language as tl
import torch.nn.functional as F


@triton.jit
def _silu_pad_kernel(
    CONV_OUT, OUT,
    total_elements,
    H_OP, W_OP, C_OUT,
    H_OUT, W_OUT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    # Load conv output elements (flattened B*C_OUT*H_OUT*W_OUT)
    # We need to map from conv_out index to padded output index
    # conv_out is (B, C_OUT, H_OUT, W_OUT)
    # out is (B, C_OUT, H_OUT+2, W_OUT+2)
    # out[b, oc, oh+1, ow+1] = silu(conv_out[b, oc, oh, ow])

    # Decode linear index into (b, oc, oh, ow)
    ow = offsets % W_OUT
    tmp = offsets // W_OUT
    oh = tmp % H_OUT
    tmp = tmp // H_OUT
    oc = tmp % C_OUT
    b = tmp // C_OUT

    vals = tl.load(CONV_OUT + offsets, mask=mask, other=0.0)

    # SiLU
    vals = vals / (1.0 + tl.exp(-vals))

    # Compute output offset in padded tensor
    # OUT[b, oc, oh+1, ow+1] = ((b * C_OUT + oc) * H_OP + (oh+1)) * W_OP + (ow+1)
    out_offsets = ((b * C_OUT + oc) * H_OP + (oh + 1)) * W_OP + (ow + 1)
    tl.store(OUT + out_offsets, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.silu = torch.nn.SiLU()
        self.pad_val = 0
        self._in_channels = in_channels
        self._out_channels = out_channels
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self._KH = ks[0]
        self._KW = ks[1]
        p = padding if isinstance(padding, tuple) else (padding, padding)
        self._PH = p[0]
        self._PW = p[1]

    def forward(self, x):
        B, C_IN, H_IN, W_IN = x.shape
        C_OUT = self._out_channels
        KH, KW = self._KH, self._KW
        PH, PW = self._PH, self._PW

        H_OUT = (H_IN + 2 * PH - (KH - 1) - 1) // 1 + 1
        W_OUT = (W_IN + 2 * PW - (KW - 1) - 1) // 1 + 1
        H_OP = H_OUT + 2
        W_OP = W_OUT + 2

        # Use F.conv2d for the convolution (same as reference nn.Conv2d forward)
        conv_out = F.conv2d(x, self.conv2d.weight, self.conv2d.bias,
                           stride=1, padding=(PH, PW))

        conv_out_flat = conv_out.contiguous().view(-1)
        total_conv_elements = B * C_OUT * H_OUT * W_OUT

        out = torch.zeros((B, C_OUT, H_OP, W_OP), dtype=x.dtype, device=x.device)
        out_flat = out  # we'll index into the full padded tensor

        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_conv_elements, BLOCK_SIZE)
        # num_blocks = 16*64*256*256 / 1024 = 65536. Too many!
        # Use larger block:
        BLOCK_SIZE = 2048
        num_blocks = triton.cdiv(total_conv_elements, BLOCK_SIZE)
        # = 32768. Still might be too many if total grid must be <= 65535
        # 16*64*256*256 = 67108864. / 2048 = 32768. OK that's fine.

        _silu_pad_kernel[(num_blocks,)](
            conv_out_flat, out,
            total_conv_elements,
            H_OP, W_OP, C_OUT,
            H_OUT, W_OUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
