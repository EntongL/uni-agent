import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(X, Y, M, S_B, S_D1, B, D1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # destination flat index f (contiguous 5D logical (B,D0,D1,D2,D3))
    # decompose to logical dims b, j:
    #   j = (f // S_D1) % D1
    #   b = (f // S_B) % B
    j = (offs // S_D1) % D1
    b = (offs // S_B) % B
    # flipped source flat index
    #   src = f + (B-1-2*b)*S_B + (D1-1-2*j)*S_D1
    src = offs + (B - 1 - 2 * b) * S_B + (D1 - 1 - 2 * j) * S_D1

    x = tl.load(X + src, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = list(x.shape)
        if x.dim() == 4:
            B = 1
            D0 = shape[0]
            D1 = shape[1]
            D2 = shape[2]
            D3 = shape[3]
        elif x.dim() == 5:
            B = shape[0]
            D0 = shape[1]
            D1 = shape[2]
            D2 = shape[3]
            D3 = shape[4]
        else:
            return torch.clip(torch.flip(x, [0, 1]), min=-1.0, max=1.0)

        # logical 5D shape (B, D0, D1, D2, D3); flip over logical dims 0,1.
        # last-dim-contiguous strides:
        #   S_B  = D0*D1*D2*D3
        #   S_D1 = D2*D3
        # For flat index f: j=(f//S_D1)%D1, b=(f//S_B)%B.
        # y[f] = clip(x[ f + (B-1-2b)*S_B + (D1-1-2j)*S_D1 ])
        S_B = D0 * D1 * D2 * D3
        S_D1 = D2 * D3

        M = x.numel()
        y = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _flip_clip_kernel[grid](x, y, M, S_B, S_D1, B, D1, BLOCK_SIZE=BLOCK_SIZE)
        return y
