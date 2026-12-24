import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(x_ptr, out_ptr, M, N,
                      BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # relu
    x = tl.maximum(x, 0.0)
    # tril: zero out strictly upper triangle
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(tril_mask & mask, x, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, C, H, W]; reference applies relu then tril on the last two dims
        orig_shape = x.shape
        B = orig_shape[0]
        C = orig_shape[1]
        H = orig_shape[2]
        W = orig_shape[3]

        x2 = x.reshape(B * C, H, W)
        x2c = x2.contiguous()
        out = torch.empty_like(x2c)

        B2 = B * C
        BLOCK_SIZE = 32

        grid = (B2, triton.cdiv(H, BLOCK_SIZE), triton.cdiv(W, BLOCK_SIZE))
        _relu_tril_kernel[grid](
            x2c, out, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(orig_shape)
