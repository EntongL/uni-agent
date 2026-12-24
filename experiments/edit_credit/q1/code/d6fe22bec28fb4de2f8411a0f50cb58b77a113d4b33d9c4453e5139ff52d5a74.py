import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(X, Y, M, S_B, S_D1, B, D1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # logical 4D shape (B, D1, D2, D3), contiguous, flip over dims 0 and 1.
    # strides: S_B = D1*D2*D3, S_D1 = D2*D3
    # decompose flat index f:  b = (f // S_B) % B,  j = (f // S_D1) % D1
    # flipped source index: src = f + (B-1-2*b)*S_B + (D1-1-2*j)*S_D1
    j = (offs // S_D1) % D1
    b = (offs // S_B) % B
    src = offs + (B - 1 - 2 * b) * S_B + (D1 - 1 - 2 * j) * S_D1

    x = tl.load(X + src, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # reference operator: x = flip(x, [0,1]); x = clip(x, -1, 1)
        # supports any contiguous tensor of rank >= 2 (flips over dims 0 and 1)
        if x.dim() < 2:
            return torch.clip(torch.flip(x, [0]), min=-1.0, max=1.0)

        B = x.shape[0]
        D1 = x.shape[1]
        tail = x[0, 0].numel()          # product of dims >= 2
        S_B = D1 * tail                 # stride of dim 0
        S_D1 = tail                     # stride of dim 1

        M = x.numel()
        y = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _flip_clip_kernel[grid](x, y, M, S_B, S_D1, B, D1, BLOCK_SIZE=BLOCK_SIZE)
        return y
