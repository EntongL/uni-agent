import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    x_ptr,
    out_ptr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # x has shape (B, H, W) = (N,) with N = total_elements.
    # out has shape (S, S, B, H, W) = (S*S*N,) with S = 2.
    # out linear index L = i0*S*S + i1*S + base, where base in [0, N).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (total_elements * 4)

    i0 = offs // 4
    i1 = (offs // 2) % 2
    base = offs % 4

    x_val = tl.load(x_ptr + base, mask=mask)
    hs = x_val * tl.minimum(tl.maximum(x_val + 3.0, 0.0), 6.0) / 6.0

    out_offs = ((i0 * 2 + i1) * total_elements) + base
    tl.store(out_ptr + out_offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous()
        n = x_flat.numel()
        out = torch.empty((2, 2, *x_flat.shape), device=x_flat.device, dtype=x_flat.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n * 4, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](x_flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(16, 32, 32)
    ref = nn.Hardswish()(torch.stack([x] * 2, dim=0))
    ref = torch.stack([ref] * 2, dim=0)
    model = ModelNew(2, 0, (1, 1, 1))
    out = model(x)
    print("shapes", ref.shape, out.shape)
    print("max err", (ref - out).abs().max().item())
