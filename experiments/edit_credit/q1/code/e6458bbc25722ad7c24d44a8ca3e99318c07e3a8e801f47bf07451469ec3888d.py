import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:  out = torch.index_select(nn.GLU(dim)(x), 1, self.index)
# where self.index = range(index_size).  nn.GLU splits the last dim in half:
#     glu(x)[:, j]      = x[:, j]                 * sigmoid(x[:, j + H])
#     glu(x)[:, H + j]  = x[:, H + j]             * sigmoid(x[:, j])
# so the (index_size,) columns selected by index_select are the first half.
# The GLU forward is computed entirely in a Triton kernel; the reference's
# final index_select over the produced GLU tensor is then applied on top.
@triton.jit
def _glu_forward_kernel(x_ptr, out_ptr,
                        input_size, H,
                        M,
                        BLOCK_M: tl.constexpr,
                        BLOCK_J: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    m_mask = m < M
    j_mask = j < H
    mask2 = m_mask[:, None] & j_mask[None, :]

    offs_x = m[:, None] * input_size + j[None, :]
    g = tl.load(x_ptr + offs_x, mask=mask2, other=0.0)
    s = tl.load(x_ptr + offs_x + H, mask=mask2, other=0.0)

    y = g * tl.sigmoid(s)

    offs_o = m[:, None] * input_size + j[None, :]
    tl.store(out_ptr + offs_o, y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B = x.shape[0]
        in_size = self.input_size
        H = in_size // 2

        # GLU forward via the Triton kernel, producing the full (B, in_size)
        # GLU(x) tensor (first-half columns are the GLU result; the second half
        # is never selected downstream, so it is left uninitialised here).
        glu_out = x.new_empty(B, in_size)

        BLOCK_M = 32
        BLOCK_J = 64
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(H, BLOCK_J))
        _glu_forward_kernel[grid](x, glu_out, in_size, H, B,
                                  BLOCK_M=BLOCK_M, BLOCK_J=BLOCK_J)

        # Reference's final op, applied to the Triton-produced GLU tensor.
        return torch.index_select(glu_out, 1, self.index)
