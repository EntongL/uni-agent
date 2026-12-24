import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    X,          # (B, input_size) fp32, contiguous
    INDEX,      # (index_size,) int
    OUT,        # (B, index_size) fp32
    B,
    half,       # input_size // 2
    index_size,
    BLOCK_B: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    bmask = b < B
    jmask = j < index_size

    mask = bmask[:, None] & jmask[None, :]

    idx = tl.load(INDEX + j, mask=jmask, other=0)  # (BLOCK_J,)

    base = b[:, None] * (2 * half)
    u_off = base + idx[None, :]              # first half (u)
    gate_off = base + half + idx[None, :]    # second half (gate)

    u_val = tl.load(X + u_off, mask=mask, other=0.0)
    gate_val = tl.load(X + gate_off, mask=mask, other=0.0)

    gate = tl.sigmoid(gate_val)
    out = gate * u_val

    out_off = b[:, None] * index_size + idx[None, :]
    tl.store(OUT + out_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape
        half = C // 2
        index_size = self.index_size

        out = torch.empty((B, index_size), device=x.device, dtype=x.dtype)

        index = self.index.to(torch.int32).contiguous()

        BLOCK_B = 16
        BLOCK_J = 32
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(index_size, BLOCK_J))
        _glu_index_select_kernel[grid](
            x, index, out, B, half, index_size,
            BLOCK_B=BLOCK_B, BLOCK_J=BLOCK_J,
        )
        return out
