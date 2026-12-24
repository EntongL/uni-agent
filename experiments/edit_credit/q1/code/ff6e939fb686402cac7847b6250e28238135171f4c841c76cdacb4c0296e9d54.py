import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X_ptr, Out_ptr,
                             batch_size, half, index_size,
                             BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < batch_size
    mask_n = offs_n < index_size
    mask = mask_m[:, None] & mask_n[None, :]

    base = offs_m[:, None] * half
    first = tl.load(X_ptr + base + offs_n[None, :], mask=mask, other=0.0)
    second = tl.load(X_ptr + base + (half + offs_n[None, :]), mask=mask, other=0.0)

    out = first * tl.sigmoid(second)

    out_base = offs_m[:, None] * index_size + offs_n[None, :]
    tl.store(Out_ptr + out_base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.index_size = index_size
        self.half = input_size // 2

    def forward(self, x):
        # Diagnostic discriminator: run the exact reference ops (self.glu then
        # contiguous index_select) so the input to the kernel is guaranteed
        # correct, then apply the candidate's exact 2D Triton store layout on a
        # torch-provided output buffer. If this passes, the 2D store layout is
        # sound and the GLU partition must be the issue; if it fails, the store
        # layout is the problem.
        g = self.glu(x)
        sel = torch.index_select(g, 1, self.index)
        batch_size = sel.shape[0]
        index_size = self.index_size
        half = self.half
        out = torch.empty((batch_size, index_size), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(batch_size, BLOCK_SIZE), triton.cdiv(index_size, BLOCK_SIZE))
        _glu_index_select_kernel[grid](sel, out, batch_size, half, index_size,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
