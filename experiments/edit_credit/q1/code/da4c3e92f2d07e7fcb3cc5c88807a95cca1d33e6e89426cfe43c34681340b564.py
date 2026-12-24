import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, batch_size, in_features,
                BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr):
    # x shape: (batch_size, in_features)
    # GLU(dim=1): split in_features into two halves of size in_features//2
    # out = x[:, :half] * sigmoid(x[:, half:])
    # out shape: (batch_size, in_features//2)
    half = in_features // 2

    pid = tl.program_id(0)

    # Each program handles one batch element
    b = pid

    # Load first half and second half
    cols = tl.arange(0, BLOCK_I)
    mask = cols < half

    a = tl.load(x_ptr + b * in_features + cols, mask=mask, other=0.0)
    b_val = tl.load(x_ptr + b * in_features + half + cols, mask=mask, other=0.0)

    result = a * tl.sigmoid(b_val)

    tl.store(out_ptr + b * half + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()

    def forward(self, x):
        batch_size = x.shape[0]
        in_features = x.shape[1]
        half = in_features // 2
        out = torch.empty((batch_size, half), device=x.device, dtype=x.dtype)

        BLOCK_I = 64
        _glu_kernel[(batch_size,)](
            x, out, batch_size, in_features,
            BLOCK_B=32, BLOCK_I=BLOCK_I,
        )
        return out
