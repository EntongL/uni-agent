import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    K: tl.constexpr,
    BLOCK_L: tl.constexpr,
    C_IN_POW2: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C_out
    oc = pid % C_out

    ic_arange = tl.arange(0, C_IN_POW2)
    ic_mask = ic_arange < C_in

    for l_start in range(0, L_out, BLOCK_L):
        l_offsets = l_start + tl.arange(0, BLOCK_L)
        l_mask = l_offsets < L_out

        acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)

        for k in tl.static_range(K):
            w_ptrs = w_ptr + oc * C_in * K + ic_arange * K + k
            w_tile = tl.load(w_ptrs, mask=ic_mask, other=0.0)
            x_ptrs = x_ptr + b * C_in * L + ic_arange[:, None] * L + (l_offsets[None, :] + k)
            x_mask_2d = ic_mask[:, None] & (l_offsets[None, :] + k < L)
            x_tile = tl.load(x_ptrs, mask=x_mask_2d, other=0.0)
            acc += tl.sum(x_tile * w_tile[:, None], 0)

        b_val = tl.load(b_ptr + oc)
        acc += b_val

        # ge(x, 0) produces bool; store as int8 (NPU bool is 1 byte)
        ge_val = (acc >= 0.0)
        # Cast to the pointer's element type for storage
        result = ge_val.to(out_ptr.dtype.element_ty)

        out_ptrs = out_ptr + b * C_out * L_out + oc * L_out + l_offsets
        tl.store(out_ptrs, result, mask=l_mask)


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

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_L = 64
        C_IN_POW2 = triton.next_power_of_2(C_in)

        grid = (B * C_out,)
        _conv1d_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            K=K,
            BLOCK_L=BLOCK_L,
            C_IN_POW2=C_IN_POW2,
        )
        return out
