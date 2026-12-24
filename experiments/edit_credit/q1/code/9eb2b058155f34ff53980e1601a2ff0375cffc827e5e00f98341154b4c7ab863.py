import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linear_kernel(
    x1_ptr, x2_ptr, weight_ptr, bias_ptr, out_ptr,
    dim1, dim2, out_features,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # out[m, n] = x1[m // dim2] * weight[n, 0]
    #          + x2[m %  dim2] * weight[n, 1] + bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < dim1 * dim2
    mask_n = offs_n < out_features

    # Reconstruct the combined_grid A matrix on the fly.
    a1 = tl.load(x1_ptr + offs_m // dim2, mask=mask_m, other=0.0)
    a2 = tl.load(x2_ptr + offs_m % dim2, mask=mask_m, other=0.0)

    # Weight rows: weight[n, 0] and weight[n, 1] (weight is (out_features, 2)).
    w0 = tl.load(weight_ptr + offs_n * 2 + 0, mask=mask_n, other=0.0)
    w1 = tl.load(weight_ptr + offs_n * 2 + 1, mask=mask_n, other=0.0)

    acc = a1[:, None] * w0[None, :] + a2[:, None] * w1[None, :]

    # Unconditional bias add (reference always uses bias); a scalar-constexpr
    # conditional around acc/load/store is unreliable on the Ascend Triton backend.
    b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias_bool:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x1, x2):
        dim1 = x1.shape[0]
        dim2 = x2.shape[0]
        out = torch.empty((dim1 * dim2, self.out_features),
                          dtype=x1.dtype, device=x1.device)
        if dim1 * dim2 > 0:
            BLOCK_M = 32
            BLOCK_N = 32
            grid = (triton.cdiv(dim1 * dim2, BLOCK_M),
                    triton.cdiv(self.out_features, BLOCK_N))
            bias = self.bias if self.bias_bool else torch.zeros_like(self.weight[0])
            _meshgrid_linear_kernel[grid](
                x1, x2, self.weight, bias, out,
                dim1, dim2, self.out_features,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                num_warps=4,
            )
        return [out]
