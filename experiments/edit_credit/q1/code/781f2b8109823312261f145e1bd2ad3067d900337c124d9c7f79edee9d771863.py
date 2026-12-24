import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(x_ptr, bias_ptr, out_ptr,
                         M, K, HW,
                         BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_HW: tl.constexpr):
    """
    x shape: (M, 2*K, HW)  where M=batch, K=in_features//2, HW=height*width
    bias shape: (K, 1, 1)
    out shape: (M, K, HW)

    GLU(dim=1): out[m, k, hw] = x[m, k, hw] * sigmoid(x[m, k+K, hw])
    then abs, then add bias[k]
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_hw = tl.program_id(2)

    # offsets
    offs_m = pid_m  # scalar M index
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    # x first half: x[m, k, hw] -> pointer offset: m * (2*K*HW) + k * HW + hw
    x_base = x_ptr + offs_m * (2 * K * HW)
    # first half indices: k in [0, K)
    idx_a = x_base + offs_k[:, None] * HW + offs_hw[None, :]
    # second half indices: k+K in [K, 2K)
    idx_b = x_base + (offs_k[:, None] + K) * HW + offs_hw[None, :]

    mask_k = offs_k < K
    mask_hw = offs_hw < HW
    mask_2d = mask_k[:, None] & mask_hw[None, :]

    a = tl.load(idx_a, mask=mask_2d, other=0.0)
    b = tl.load(idx_b, mask=mask_2d, other=0.0)

    # GLU: a * sigmoid(b)
    sigmoid_b = tl.sigmoid(b)
    glu_out = a * sigmoid_b

    # abs
    glu_out = tl.abs(glu_out)

    # add bias: bias shape (K, 1, 1), so bias[k]
    bias_vals = tl.load(bias_ptr + offs_k, mask=mask_k, other=0.0)
    result = glu_out + bias_vals[:, None]

    # store to out[m, k, hw]
    out_idx = out_ptr + offs_m * (K * HW) + offs_k[:, None] * HW + offs_hw[None, :]
    tl.store(out_idx, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.K = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # x shape: (M, 2*K, H, W)
        M, C, H, W = x.shape
        K = self.K
        HW = H * W

        # reshape to (M, C, HW) for contiguous processing
        x_3d = x.reshape(M, C, HW)

        out = torch.empty((M, K, HW), device=x.device, dtype=x.dtype)

        BLOCK_K = 16
        BLOCK_HW = 32

        grid = (M, triton.cdiv(K, BLOCK_K), triton.cdiv(HW, BLOCK_HW))
        _glu_abs_bias_kernel[grid](
            x_3d, self.bias, out,
            M, K, HW,
            BLOCK_M=1, BLOCK_K=BLOCK_K, BLOCK_HW=BLOCK_HW,
        )

        return out.reshape(M, K, H, W)
