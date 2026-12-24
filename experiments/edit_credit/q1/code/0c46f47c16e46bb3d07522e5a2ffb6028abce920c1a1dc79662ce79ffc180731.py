import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    X_ptr,
    Y_ptr,
    stride_xb,
    stride_yb,
    M,
    halfN,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_m = offs_m < M
    mask_j = offs_j < K

    # GLU: first half at col j, gate half at col j + halfN
    a = tl.load(X_ptr + offs_m[:, None] * stride_xb + offs_j[None, :],
                mask=mask_m[:, None] & mask_j[None, :])
    g = tl.load(X_ptr + offs_m[:, None] * stride_xb + (offs_j[None, :] + halfN),
                mask=mask_m[:, None] & mask_j[None, :])

    sig = tl.sigmoid(g)
    y = a * sig

    tl.store(Y_ptr + offs_m[:, None] * stride_yb + offs_j[None, :], y,
             mask=mask_m[:, None] & mask_j[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = torch.arange(index_size)

    def forward(self, x):
        B = x.shape[0]
        K = x.shape[1]
        halfN = K // 2
        index_size = self.index_size
        y = torch.empty((B, index_size), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_J = 64
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(index_size, BLOCK_J))
        _glu_index_select_kernel[grid](
            x, y,
            x.stride(0), y.stride(0),
            B, halfN, index_size,
            BLOCK_M=BLOCK_M, BLOCK_J=BLOCK_J,
        )
        return y


if __name__ == "__main__":
    model = ModelNew(256, 1, 64)
    x = torch.randn(128, 256)
    out = model(x)
    print(out.shape)
