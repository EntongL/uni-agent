import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_pow_kernel(
    x_ptr, y_ptr, out1_ptr, out2_ptr,
    in_features, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # logical_and(x > 0, y < in_features) -> float
    cond = (x > 0) & (y < in_features)
    out1 = tl.where(cond, 1.0, 0.0)

    # x^2 + y^2
    out2 = x * x + y * y

    tl.store(out1_ptr + offsets, out1, mask=mask)
    tl.store(out2_ptr + offsets, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shape = x.shape
        n_elements = x.numel()

        out1 = torch.empty(shape, dtype=torch.float32, device=x.device)
        out2 = torch.empty(shape, dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_and_pow_kernel[grid](
            x, y, out1, out2,
            self.in_features, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out1, out2
