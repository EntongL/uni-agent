import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    width, out_width,
    IN_C: tl.constexpr,
    OUT_C: tl.constexpr,
    KSIZE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Conv1d (stride=1, padding=0, dilation=1), NCHW layout, computed in fp32.
    # out[bn, oc, w] = sum_ic sum_k x[bn, ic, w + k] * w[oc, ic, k] + bias[oc]
    pid = tl.program_id(0)
    oc = pid % OUT_C
    bn = pid // OUT_C

    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < out_width
    ic_idx = tl.arange(0, IN_C)

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(KSIZE):
        p = w_idx + k
        p_mask = w_mask & (p < width)
        # x_tile: (BLOCK_W, IN_C)
        x_tile = tl.load(x_ptr + (bn * IN_C) * width + p[:, None]
                         + ic_idx[None, :],
                         mask=p_mask[:, None], other=0.0).to(tl.float32)
        # w_tile: (IN_C,); weight[oc, ic, k]
        w_tile = tl.load(w_ptr + oc * IN_C * KSIZE + ic_idx * KSIZE + k
                         ).to(tl.float32)
        acc += tl.sum(x_tile * w_tile[None, :], axis=1)

    acc += tl.load(b_ptr + oc).to(tl.float32)
    tl.store(out_ptr + (bn * OUT_C + oc) * out_width + w_idx,
             acc.to(out_ptr.dtype.element_ty), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out_width = W - K + 1
        # Compute the conv in float32 to avoid fp16/bf16 reduction artifacts.
        x_f = x.float()
        out = torch.empty((B, C_out, out_width), device=x.device, dtype=torch.float32)
        BLOCK_W = 256
        grid = (B * C_out,)
        _conv1d_kernel[grid](
            x_f, self.conv.weight, self.conv.bias, out,
            W, out_width,
            IN_C=C_in,
            OUT_C=C_out,
            KSIZE=K,
            BLOCK_W=BLOCK_W,
        )
        # add the module's extra bias (bias_shape broadcast over width)
        return out + self.bias
