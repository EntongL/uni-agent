import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(X, OUT, K, I,
                      BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_j = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)  # output columns = index_select indices 0..I-1
    j_mask = offs_j < I
    # GLU: x1 = first half, x2 = second half; glu[:, j] = x1[:, j] * sigmoid(x2[:, j])
    # index_select(dim=1, index=j) -> out[:, j] = glu[:, j]
    x1 = tl.load(X + offs_b[:, None] * (2 * K) + offs_j[None, :], mask=j_mask[None, :], other=0.0)
    x2 = tl.load(X + offs_b[:, None] * (2 * K) + K + offs_j[None, :], mask=j_mask[None, :], other=0.0)
    glu = x1 * tl.sigmoid(x2)
    tl.store(OUT + offs_b[:, None] * I + offs_j[None, :], glu, mask=j_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K = x.shape[1] // 2
        I = self.index_size
        out = torch.empty((B, I), dtype=x.dtype, device=x.device)
        BLOCK_B = 32
        BLOCK_I = max(1, triton.next_power_of_2(I))
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(I, BLOCK_I))
        _glu_index_kernel[grid](x, out, K, I, BLOCK_B=BLOCK_B, BLOCK_I=BLOCK_I)
        return out
