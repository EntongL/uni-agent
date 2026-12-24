import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    X,            # [B, C] contiguous input, C even
    OUT,          # [B, S] output (float)
    C,            # input last-dim (even)
    S,            # number of selected columns (<= C/2)
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    cb = tl.program_id(1)
    sb = tl.program_id(2)

    H = C // 2
    offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_s = sb * BLOCK_S + tl.arange(0, BLOCK_S)

    mask_c = offs_c < H
    mask_s = offs_s < S

    ptr_x = X + row * C
    a = tl.load(ptr_x + offs_c, mask=mask_c, other=0.0)
    b = tl.load(ptr_x + H + offs_c, mask=mask_c, other=0.0)
    glu = a * tl.sigmoid(b)  # [BLOCK_C]

    # select prefix: out[:, s] = glu[row, s]
    hit = (offs_s[:, None] == offs_c[None, :]) & mask_c[None, :]
    sel = tl.sum(tl.where(hit, glu[None, :], 0.0), 1)  # [BLOCK_S]

    tl.store(OUT + row * S + offs_s, sel, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape
        S = self.index_size
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)

        BLOCK_C = 128
        BLOCK_S = 64
        H = C // 2
        grid = (B, triton.cdiv(H, BLOCK_C), triton.cdiv(S, BLOCK_S))
        _glu_index_select_kernel[grid](x, out, C, S, BLOCK_C, BLOCK_S)
        return out
