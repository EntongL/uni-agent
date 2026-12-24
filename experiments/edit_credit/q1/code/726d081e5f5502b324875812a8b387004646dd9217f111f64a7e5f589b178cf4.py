import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                B, C, D,
                                BLOCK_B: tl.constexpr,
                                BLOCK_C: tl.constexpr,
                                BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_c = tl.arange(0, BLOCK_C)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mb = offs_b < B

    x = tl.load(x_ptr + offs_b, mask=mb, other=0)
    oh = tl.where(offs_c[None, :] == x[:, None], 1.0, 0.0)  # [BLOCK_B, BLOCK_C] one-hot rows

    # W is the captured float32 buffer (D, C) (== reference Linear weight (out,in)); row-major.
    # y = one_hot @ W^T  ==  torch F.linear(x, W):  [BLOCK_B,BLOCK_C] x [BLOCK_C,BLOCK_D] -> [BLOCK_B,BLOCK_D]
    w = tl.load(w_ptr + offs_d[:, None] * C + offs_c[None, :])  # [BLOCK_D, BLOCK_C] == W^T

    y = tl.dot(oh, w)  # [BLOCK_B, BLOCK_D]
    bias = tl.load(b_ptr + offs_d)  # contiguous [BLOCK_D]
    y = y + bias[None, :]
    y = tl.maximum(y, 0.0)

    optr = out_ptr + offs_b[:, None] * D + offs_d[None, :]
    tl.store(optr, y, mask=mb[:, None])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        # float32 params with numel (embedding_dim, classes) and (embedding_dim,).
        self.weight = nn.Parameter(torch.empty(self.embedding_dim, self.classes, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        x = x.reshape(-1)
        B = x.numel()
        C = self.classes
        D = self.embedding_dim
        out = torch.empty((B, D), dtype=torch.float32, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_D = 64
        BLOCK_B = 8
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(D, BLOCK_D))
        _one_hot_linear_relu_kernel[grid](x, self.weight, self.bias, out,
                                          B, C, D,
                                          BLOCK_B=BLOCK_B,
                                          BLOCK_C=BLOCK_C,
                                          BLOCK_D=BLOCK_D)
        return out
