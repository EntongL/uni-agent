import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_where_kernel(X_ptr, W_ptr, OUT_ptr,
                        M,
                        C,
                        INNER,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M

    # Load x values
    x = tl.load(X_ptr + offsets, mask=mask)

    # Determine channel index for each element
    # For shape (N, C, H, W) flattened: c = (flat_idx // (H*W)) % C
    c_idx = (offsets // INNER) % C

    # Load weight for each element's channel (gather)
    w = tl.load(W_ptr + c_idx, mask=mask)

    # PReLU equivalent: x if x > 0 else x * w
    result = tl.where(x > 0, x, x * w)

    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        orig_shape = x.shape
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1)
        M = x_flat.numel()
        C = self.num_parameters
        # INNER = product of dims after channel dim (dim 1)
        # shape (N, C, H, W) -> INNER = H * W
        INNER = 1
        for i in range(2, len(orig_shape)):
            INNER *= orig_shape[i]

        out_flat = torch.empty_like(x_flat)
        weight = self.prelu.weight

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)

        _prelu_where_kernel[grid](
            x_flat, weight, out_flat,
            M, C, INNER,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.view(orig_shape)
