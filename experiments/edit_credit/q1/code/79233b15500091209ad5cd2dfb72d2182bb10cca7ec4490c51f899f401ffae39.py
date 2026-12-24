import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def triu_matmul_mul_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_features: tl.constexpr, out_features: tl.constexpr,
):
    row = tl.program_id(0)
    BLOCK_K: tl.constexpr = 4
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < in_features
    x_row = tl.load(x_ptr + row * in_features + k_offs, mask=k_mask, other=0.0)

    j_offs = tl.arange(0, out_features)
    weight_vals = tl.load(
        weight_ptr + j_offs[:, None] * in_features + k_offs[None, :],
        mask=k_mask[None, :], other=0.0,
    )
    result = tl.sum(x_row[None, :] * weight_vals, axis=1)

    mask = j_offs >= row
    result = tl.where(mask, result, 0.0)

    bias_val = tl.load(bias_ptr + j_offs)
    result = result * bias_val

    tl.store(out_ptr + row * out_features + j_offs, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            in_features=self.in_features, out_features=self.out_features,
        )
        return out
