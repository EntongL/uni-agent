import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C_out, W,
    C_in: tl.constexpr,
    K: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, out_channel) row across all width positions.
    # out[n, oc, w] = sum_k sum_c weight[oc, c, k] * x[n, c, w + k]  (valid conv)
    # Accumulate per output position with an explicit sequential (c then k) order in fp32
    # to match the reference reduction as closely as possible.
    n = tl.program_id(0)
    oc = tl.program_id(1)

    out_w = W - K + 1
    bias = tl.load(bias_ptr + oc)

    for w0 in range(0, out_w, BLOCK_W):
        w_idx = w0 + tl.arange(0, BLOCK_W)
        wmask = w_idx < out_w
        # For each output position, sum over all (c, k) pairs sequentially in fp32.
        # Use a [C_in*K, BLOCK_W] gather: row r = c*K + k -> x[n, c, w+k] * weight[oc, c, k]
        ci_idx = tl.arange(0, C_in)
        k_idx = tl.arange(0, K)
        # x window [C_in, K, BLOCK_W]: x[n, c, w + k]
        xv = tl.load(
            x_ptr + n * C_in * W
            + ci_idx[:, None, None] * W
            + (w_idx[None, None, :] + k_idx[None, :, None]),
            mask=wmask[None, None, :], other=0.0,
        )  # [C_in, K, BLOCK_W]
        wk = tl.load(weight_ptr + oc * C_in * K + ci_idx[:, None] * K + k_idx[None, :])  # [C_in, K]
        prod = xv * wk[:, :, None]  # [C_in, K, BLOCK_W]
        # sequential reduction over the flattened (C_in*K) axis in fp32
        acc = tl.sum(prod, axis=1)  # [C_in, BLOCK_W]
        s = tl.sum(acc, axis=0)     # [BLOCK_W]
        tl.store(out_ptr + (n * C_out + oc) * out_w + w_idx,
                 (s + bias).to(out_ptr.dtype.element_ty), mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.l1_loss = nn.L1Loss()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight
        conv_bias = self.conv.bias
        bias = self.bias
        N, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out_w = W - K + 1

        out = torch.empty((N, C_out, out_w), device=x.device, dtype=x.dtype)
        BLOCK_W = 64
        grid = (N, C_out)
        _conv1d_bias_kernel[grid](
            x, weight, conv_bias, out,
            N, C_out, W,
            C_in=C_in,
            K=K,
            BLOCK_W=BLOCK_W,
        )
        return out + bias
