import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_lor_kernel(
    W_ptr, x_ptr, y_ptr, out_ptr,
    N, D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_m = offs_m < N
    mask_d = offs_d < D
    mask2d = mask_m[:, None] & mask_d[None, :]

    ix = tl.load(x_ptr + offs_m, mask=mask_m, other=0)
    iy = tl.load(y_ptr + offs_m, mask=mask_m, other=0)

    Wx = W_ptr + ix[:, None] * D + offs_d[None, :]
    Wy = W_ptr + iy[:, None] * D + offs_d[None, :]
    ex = tl.load(Wx, mask=mask2d, other=0.0)
    ey = tl.load(Wy, mask=mask2d, other=0.0)

    res = (ex != 0.0) | (ey != 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x, y):
        W = self.embedding.weight
        D = W.shape[1]
        dev = x.device

        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        N = x_flat.numel()

        out_flat = torch.empty((N, D), dtype=torch.bool, device=dev)

        BLOCK_M = 16
        BLOCK_D = 64
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(D, BLOCK_D))
        _embed_lor_kernel[grid](W, x_flat, y_flat, out_flat, N, D,
                                BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D)

        return out_flat.reshape(tuple(x.shape) + (D,))
