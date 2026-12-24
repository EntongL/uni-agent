import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, Out,
                    num_classes,
                    M,
                    BLOCK_M: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # Load input class indices (int32), shape [BLOCK_M]
    x_vals = tl.load(X + offs_m, mask=mask_m, other=0)

    # Column offsets for one-hot dimension, shape [BLOCK_K]
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < num_classes

    # Reshape for 2D broadcasting: x_vals -> [BLOCK_M, 1], offs_k -> [1, BLOCK_K]
    x_vals_2d = tl.reshape(x_vals, (BLOCK_M, 1))
    offs_k_2d = tl.reshape(offs_k, (1, BLOCK_K))

    # Broadcast masks to 2D
    mask_m_2d = tl.reshape(mask_m, (BLOCK_M, 1))
    mask_k_2d = tl.reshape(mask_k, (1, BLOCK_K))
    mask_2d = mask_m_2d & mask_k_2d  # broadcasts to [BLOCK_M, BLOCK_K]

    # Compare: result[m, k] = 1 if x_vals[m] == k else 0
    result = (x_vals_2d == offs_k_2d).to(tl.int64)  # broadcasts to [BLOCK_M, BLOCK_K]
    zero = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int64)
    result = tl.where(mask_2d, result, zero)

    # Compute 2D row/col index components for pointer arithmetic
    # row_offsets: [BLOCK_M, 1] broadcast to [BLOCK_M, BLOCK_K]
    row_off_2d = tl.reshape(offs_m, (BLOCK_M, 1))  # [BLOCK_M, 1]
    col_off_2d = tl.reshape(offs_k, (1, BLOCK_K))  # [1, BLOCK_K]
    # linear offset = row * num_classes + col, broadcasts to [BLOCK_M, BLOCK_K]
    linear_off = row_off_2d * num_classes + col_off_2d  # [BLOCK_M, BLOCK_K] via broadcast

    out_ptrs = Out + linear_off
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        x_reshaped = torch.reshape(x, self.input_shape)
        M = x_reshaped.numel()
        num_classes = self.num_classes

        out_shape = tuple(self.input_shape) + (num_classes,)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        BLOCK_M = 16
        BLOCK_K = triton.next_power_of_2(num_classes)

        grid = (triton.cdiv(M, BLOCK_M),)
        _one_hot_kernel[grid](x_reshaped, out, num_classes, M,
                             BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
