import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_rot90_kernel(x_ptr, out_ptr, threshold,
                        dim1: tl.constexpr, dim2: tl.constexpr,
                        BLOCK1: tl.constexpr, BLOCK2: tl.constexpr):
    # output shape: (b, dim2, dim1), out[j, i] = x[b, i, j] > threshold
    b = tl.program_id(0)
    j = tl.program_id(1) * BLOCK2
    i = tl.program_id(2) * BLOCK1
    # load x[b, i:i+B1, j:j+B2]
    x_off = (b * dim1 * dim2) + (i * dim2) + j
    x = tl.load(x_ptr + x_off)
    result = x > threshold
    # store to out[b, j:j+B2, i:i+B1] => transpose
    out_off = (b * dim2 * dim1) + (j * dim1) + i
    tl.store(out_ptr + out_off, tl.trans(result))


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        out_shape = [self.tensor.shape[0], self.tensor.shape[3], self.tensor.shape[2]]
        dtype = self.tensor.dtype
        rotated = torch.empty(out_shape, device=self.tensor.device, dtype=dtype)
        BLOCK1 = 16
        BLOCK2 = 8
        grid = [
            self.tensor.shape[0],
            triton.cdiv(self.tensor.shape[2], BLOCK2),
            triton.cdiv(self.tensor.shape[3], BLOCK1),
        ]
        _mask_rot90_kernel[grid](
            self.tensor, rotated, threshold,
            self.tensor.shape[1], self.tensor.shape[2],
            BLOCK1, BLOCK2,
        )
        return rotated
