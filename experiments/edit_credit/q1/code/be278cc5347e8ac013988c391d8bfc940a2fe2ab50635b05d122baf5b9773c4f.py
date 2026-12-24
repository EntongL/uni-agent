import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(x, weight, conv_bias, add_bias, out,
                        B, C_in, C_out, K, W, W_out):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    t_block_start = tl.program_id(2) * BLOCK_T
    offs_t = t_block_start + tl.arange(0, BLOCK_T)
    t_mask = offs_t < W_out

    acc = tl.zeros((BLOCK_T,), dtype=x.dtype)
    for ic in range(C_in):
        for k in range(K):
            x_vals = tl.load(x + b * C_in * W + ic * W + (offs_t + k))
            w_val = tl.load(weight + oc * C_in * K + ic * K + k)
            acc += x_vals * w_val
    # add conv bias
    cb = tl.load(conv_bias + oc)
    acc += cb
    acc = tl.maximum(acc, 0)  # relu
    ab = tl.load(add_bias + oc)  # add_bias shape (C_out, 1)
    acc += ab
    out_ptr = out + (b * C_out + oc) * W_out + offs_t
    tl.store(out_ptr, acc, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.C_in = in_channels
        self.C_out = out_channels
        self.K = kernel_size[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        W_out = W - self.K + 1
        out = torch.empty((B, self.C_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK_T = 32
        grid = (B, self.C_out, triton.cdiv(W_out, BLOCK_T))
        _conv1d_relu_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            B, C_in, self.C_out, self.K, W, W_out,
            BLOCK_T=BLOCK_T,
        )
        return out
