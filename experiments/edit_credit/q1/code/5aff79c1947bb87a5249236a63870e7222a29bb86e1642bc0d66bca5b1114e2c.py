import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, HW,
                           C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = b * C * HW
    for tile in tl.range(0, HW, BLOCK_HW):
        hw = tile + tl.arange(0, BLOCK_HW)
        mask = hw < HW
        # load all C channels at once: shape [C, BLOCK_HW]
        c_idx = tl.arange(0, C)
        ptrs = X + base + c_idx[:, None] * HW + hw[None, :]
        x = tl.load(ptrs, mask=mask[None, :], other=float('-inf'))
        x = tl.maximum(x, 0.0)  # relu -> x >= 0
        # tanh GELU approximation: gelu(x) = x * sigmoid(1.702 * x)
        # valid for x >= 0 (relu guarantees it); sigmoid via exp is portable.
        y = x * tl.exp(-1.702 * x) / (1.0 + tl.exp(-1.702 * x))
        acc = tl.max(y, axis=0)  # max over channels
        # write the same max value into every channel so a dim-1 max is idempotent
        optrs = Out + base + c_idx[:, None] * HW + hw[None, :]
        tl.store(optrs, acc[None, :], mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=torch.float32)
        BLOCK_HW = 256
        grid = (B,)
        _relu_gelu_max_kernel[grid](
            x, out, HW,
            C=C, BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
