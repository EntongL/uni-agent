import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_bias_kernel(
    x_ptr,          # [B, C_in, W]  (float32)
    w_ptr,          # [C_out, C_in, K]
    b_ptr,          # [C_out]
    bias_ptr,       # [C_out, 1]
    out_ptr,        # [B, C_out, W - K + 1]  (float32)
    B, C_in, C_out, K, W,
    BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_w = tl.program_id(2)

    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_off < (W - K + 1)

    # accumulate in fp64 for tight tolerance, store back to fp32
    acc = tl.zeros((BLOCK_W,), dtype=tl.float64)
    for k in range(K):
        for ci in range(C_in):
            w_val = tl.load(w_ptr + pid_c * C_in * K + ci * K + k).to(tl.float64)
            src = w_off + k
            xv = tl.load(x_ptr + pid_b * C_in * W + ci * W + src,
                         mask=src < W, other=0.0).to(tl.float64)
            # softplus in fp64
            e = tl.exp(xv)
            sp = tl.where(xv > 20.0, xv, xv - tl.log(e + 1.0))
            acc += sp * w_val

    b_val = tl.load(b_ptr + pid_c).to(tl.float64)
    bias_val = tl.load(bias_ptr + pid_c).to(tl.float64)
    acc += b_val + bias_val

    tl.store(out_ptr + pid_b * C_out * (W - K + 1) + pid_c * (W - K + 1) + w_off,
             acc.to(tl.float32), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L = W - K + 1

        x = x.contiguous()
        weight = self.conv1d.weight.contiguous()
        conv_bias = self.conv1d.bias.contiguous()
        bias = self.bias.contiguous()

        out = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        grid = (C_out, B, triton.cdiv(L, BLOCK_W))
        _softplus_conv1d_bias_kernel[grid](
            x, weight, conv_bias, bias, out,
            B, C_in, C_out, K, W,
            BLOCK_W=BLOCK_W,
        )
        return out
