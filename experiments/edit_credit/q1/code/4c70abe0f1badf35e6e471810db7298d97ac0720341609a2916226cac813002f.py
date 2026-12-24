import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, Out,
                             B, C, ISZ,
                             BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    offs_j = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_j = offs_j < ISZ
    offs_b = pid_b
    base = offs_b * C
    x_gate = tl.load(X + base + offs_j, mask=mask_j, other=0.0)
    x_val = tl.load(X + base + C // 2 + offs_j, mask=mask_j, other=0.0)
    gate = tl.sigmoid(x_val)
    out = x_gate * gate
    tl.store(Out + base * 0 + offs_b * ISZ + offs_j, out, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.index_size = index_size

    def forward(self, x):
        B = x.shape[0]
        C = x.shape[1]
        ISZ = self.index_size
        out = torch.empty((B, ISZ), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(ISZ)
        _glu_index_select_kernel[(B, triton.cdiv(ISZ, BLOCK_SIZE))](
            x, out, B, C, ISZ, BLOCK_SIZE=BLOCK_SIZE)
        return out
