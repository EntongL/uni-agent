import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X_ptr, SILU_ptr, H2_ptr,
                     B, K,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < K
    base = X_ptr + row * (2 * K)
    h1 = tl.load(base + cols, mask=mask, other=0.0)
    h2 = tl.load(base + K + cols, mask=mask, other=0.0)
    silu_h1 = h1 * tl.sigmoid(h1)
    tl.store(SILU_ptr + row * K + cols, silu_h1, mask=mask)
    tl.store(H2_ptr + row * K + cols, h2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def npu(self, device):
        return self.to(device)

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        B, F = x.shape
        K = F // 2
        silu_out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        h2_out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _silu_glu_kernel[(B,)](x, silu_out, h2_out, B, K, BLOCK_SIZE=BLOCK_SIZE)
        return silu_out, h2_out
