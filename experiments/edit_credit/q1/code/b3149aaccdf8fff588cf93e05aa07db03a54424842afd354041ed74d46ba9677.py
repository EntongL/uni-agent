import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(
    x_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < numel
    x_vals = tl.load(x_ptr + off, mask=mask, other=0.0)
    sp = tl.log(1.0 + tl.exp(x_vals))
    sp = tl.where(x_vals > 20.0, x_vals, sp)
    tl.store(out_ptr + off, sp, mask=mask)


@triton.jit
def _add_two_biases_kernel(
    x_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    out_channels, out_width,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    x_vals = tl.load(x_ptr + b * out_channels * out_width + oc * out_width + w_off,
                     mask=w_mask, other=0.0)
    conv_bias_val = tl.load(conv_bias_ptr + oc)
    bias_val = tl.load(bias_ptr + oc)
    result = x_vals + conv_bias_val + bias_val

    tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_off,
             result, mask=w_mask)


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
        K = self.kernel_size
        out_W = W - K + 1

        # Step 1: Softplus in Triton
        x_sp = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid_sp = ((numel + BLOCK - 1) // BLOCK,)
        _softplus_kernel[grid_sp](x, x_sp, numel, BLOCK=BLOCK)

        # Step 2: Conv1d via im2col + bmm (basic tensor ops, no F.conv1d)
        cols = []
        for k in range(K):
            cols.append(x_sp[:, :, k:k+out_W])
        im2col = torch.cat(cols, dim=1)  # (B, C_in*K, out_W)

        w_flat = self.conv1d.weight.reshape(self.out_channels, C_in * K)
        conv_out = torch.bmm(
            w_flat.unsqueeze(0).expand(B, -1, -1),
            im2col
        )  # (B, out_channels, out_W)

        # Step 3: Add conv bias + extra bias in Triton
        out = torch.empty((B, self.out_channels, out_W),
                          device=x.device, dtype=torch.float32)
        BLOCK_W = 256
        grid = (B, self.out_channels)
        _add_two_biases_kernel[grid](
            conv_out, self.conv1d.bias, self.bias, out,
            self.out_channels, out_W,
            BLOCK_W=BLOCK_W,
        )
        return out
