import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    K: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (b, oc): pid = b * C_out + oc
    b = pid // C_out
    oc = pid % C_out

    for l_start in range(0, L_out, BLOCK_L):
        l_offsets = l_start + tl.arange(0, BLOCK_L)
        l_mask = l_offsets < L_out

        acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)

        for ic_start in range(0, C_in, BLOCK_IC):
            ic_offsets = ic_start + tl.arange(0, BLOCK_IC)
            ic_mask = ic_offsets < C_in
            for k in tl.static_range(K):
                # out[b, oc, t] = sum x[b, ic, t+k] * w[oc, ic, k]
                # x index: b * C_in * L + ic * L + (t + k)
                x_ptrs = x_ptr + b * C_in * L + ic_offsets[:, None] * L + (l_offsets[None, :] + k)
                x_mask = ic_mask[:, None] & (l_offsets[None, :] + k < L)
                x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
                # w[oc, ic, k]
                w_ptrs = w_ptr + oc * C_in * K + ic_offsets * K + k
                w_tile = tl.load(w_ptrs, mask=ic_mask, other=0.0)
                acc += tl.sum(x_tile * w_tile[:, None], 0)

        # add bias
        b_val = tl.load(b_ptr + oc)
        acc += b_val

        # relu (ge with 0)
        acc = tl.maximum(acc, tl.zeros((), dtype=acc.dtype))

        out_ptrs = out_ptr + b * C_out * L_out + oc * L_out + l_offsets
        tl.store(out_ptrs, acc, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        BLOCK_IC = 16

        grid = (B * C_out,)
        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            K=K,
            BLOCK_L=BLOCK_L, BLOCK_IC=BLOCK_IC,
        )
        return out
