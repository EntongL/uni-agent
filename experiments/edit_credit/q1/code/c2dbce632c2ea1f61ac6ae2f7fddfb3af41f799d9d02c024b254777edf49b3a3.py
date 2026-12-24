import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X_ptr, OUT_ptr,
                     B, K,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < K
    base = X_ptr + row * (2 * K)
    x_left = tl.load(base + cols, mask=mask, other=0.0)
    x_right = tl.load(base + K + cols, mask=mask, other=0.0)
    # fuse: out = silu(left) * right  (effective SiLU_GLU)
    out = (x_left * tl.sigmoid(x_left)) * x_right
    tl.store(OUT_ptr + row * K + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def npu(self, device):
        return self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, F = x.shape
        K = F // 2
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _silu_glu_kernel[(B,)](x, out, B, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
