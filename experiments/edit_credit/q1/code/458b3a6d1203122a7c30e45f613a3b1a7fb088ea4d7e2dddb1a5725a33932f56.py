import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    X,            # [B, C] input, C even
    IDX,          # [S] integer index tensor (row indices into post-GLU last dim)
    OUT,          # [B, S] output
    C,            # full input channel count (even)
    D,            # post-GLU last dim = C // 2
    S,            # number of selected columns
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    cb = tl.program_id(1)
    sb = tl.program_id(2)

    offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_s = sb * BLOCK_S + tl.arange(0, BLOCK_S)

    mask_c = offs_c < D
    mask_s = offs_s < S

    ptr_x = X + row * C
    a = tl.load(ptr_x + offs_c, mask=mask_c, other=0.0)
    b = tl.load(ptr_x + D + offs_c, mask=mask_c, other=0.0)
    glu = a * tl.sigmoid(b)  # [BLOCK_C] values of post-GLU last dim for this c-block

    # idx[s] is the post-GLU column chosen for output column s (broadcast per row)
    idx = tl.load(IDX + offs_s, mask=mask_s, other=D)  # [BLOCK_S]
    hit = (idx[:, None] == offs_c[None, :]) & mask_c[None, :]
    sel = tl.sum(tl.where(hit, glu[None, :], 0.0), 1)  # [BLOCK_S]

    tl.store(OUT + row * S + offs_s, sel, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.index_size = index_size
        # post-GLU last dim; index_select is applied on dim=1 over this width
        self.D = self.glu.in_features // 2

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape
        D = self.D
        idx = self.index
        S = idx.shape[0]
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)

        BLOCK_C = 128
        BLOCK_S = 64
        grid = (B, triton.cdiv(D, BLOCK_C), triton.cdiv(S, BLOCK_S))
        _glu_index_select_kernel[grid](x, idx, out, C, D, S, BLOCK_C, BLOCK_S)
        return out
