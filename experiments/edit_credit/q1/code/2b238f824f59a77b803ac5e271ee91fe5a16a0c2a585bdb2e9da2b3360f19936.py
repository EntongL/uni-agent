import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _threshold_gt_rot90_kernel(tensor_ptr, output_ptr, threshold,
                                total_elements, BLOCK: tl.constexpr):
    # tensor shape: [B, 16, 5, 5] (dims 0..3), total_elements = B*16*5*5
    # output = rot90(tensor > threshold, k=1, dims=(1,2))
    # rot90 with k=1 on dims (1,2): out[b, i, j, k] = in[b, k, N-1-i, j]
    # where N=5 for the spatial dims
    # Actually rot90(m, k=1, dims=(1,2)) means:
    # result[..., i, j, ...] = original[..., N-1-j, i, ...]
    # For a 2D matrix M, rot90(M, 1) gives M_rot[i,j] = M[N-1-j, i]
    # So for our 4D tensor [B, 16, 5, 5]:
    # out[b, c, i, j] = tensor[b, c, 4-j, i]  (since N=5, N-1=4)
    # Wait, let me be more careful. rot90 with dims=(1,2) on a [B,16,5,5] tensor:
    # It rotates the sub-matrix at dims 1,2. But dim 1 has size 16 and dim 2 has size 5.
    # Actually, looking at the shape [128, 16, 5, 5], dims=(1,2) refers to axes 1 and 2.
    # Axis 1 has size 16, axis 2 has size 5. These are not square, so rot90 would fail...
    # Unless torch.rot90 handles non-square by just transposing and flipping.
    # Let me check: torch.rot90(m, k=1, dims=(1,2)) for non-square:
    # It's equivalent to: flip(transpose(m, dims), dim=dims[1])
    # For k=1: result = flip(transpose(input, dim0=dims[1], dim1=dims[0]), dim=dims[0])
    # Actually the standard definition: rot90(m, k=1) = flip(transpose(m), 0)
    # For general dims: rot90(m, k, dims) where dims=(d0, d1):
    #   k=1: flip(transpose(m, d0, d1), d0)
    # So for dims=(1,2): transpose axes 1 and 2, then flip axis 1.
    # Input shape [128, 16, 5, 5]: after transpose(1,2) -> [128, 5, 16, 5]
    # Then flip axis 1 (size 5): out[b, i, c, j] = transposed[b, 4-i, c, j]
    # transposed[b, i, c, j] = input[b, c, i, j]
    # So: out[b, i, c, j] = input[b, c, 4-i, j]
    #
    # Let me verify with a simpler approach. The output shape is [128, 5, 16, 5].
    # out[b, i, c, j] where i in [0,5), c in [0,16), j in [0,5)
    # out[b, i, c, j] = (tensor > threshold)[b, c, 4-i, j]

    pid = tl.program_id(0)
    # Output shape: [128, 5, 16, 5], total = 128*5*16*5 = 51200
    # Linear index in output: idx = ((b * 5 + i) * 16 + c) * 5 + j
    # We process BLOCK elements at a time

    offset = pid * BLOCK
    mask = offset + tl.arange(0, BLOCK) < total_elements
    linear_idx = offset + tl.arange(0, BLOCK)

    # Decompose linear_idx into [b, i, c, j]
    j = linear_idx % 5
    tmp = linear_idx // 5
    c = tmp % 16
    tmp = tmp // 16
    i = tmp % 5
    b = tmp // 5

    # Read from input: input[b, c, 4-i, j]
    # Input linear index: ((b * 16 + c) * 5 + (4-i)) * 5 + j
    input_linear = ((b * 16 + c) * 5 + (4 - i)) * 5 + j

    values = tl.load(tensor_ptr + input_linear, mask=mask, other=0)
    result = (values > threshold).to(tl.int8)

    tl.store(output_ptr + linear_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))
        self.tensor_shape = tensor_shape

    def forward(self, threshold=0.0):
        tensor = self.tensor
        shape = tensor.shape
        # shape: [B, 16, 5, 5]
        B = shape[0]
        # Output shape after rot90(k=1, dims=(1,2)): [B, 5, 16, 5]
        out_shape = [B, shape[2], shape[1], shape[3]]
        output = torch.empty(out_shape, device=tensor.device, dtype=torch.bool)

        total_elements = B * shape[2] * shape[1] * shape[3]
        BLOCK = 256
        grid = (triton.cdiv(total_elements, BLOCK),)

        _threshold_gt_rot90_kernel[grid](
            tensor, output, threshold,
            total_elements,
            BLOCK=BLOCK,
        )

        return output
