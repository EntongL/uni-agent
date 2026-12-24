import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, K, BLOCK_SIZE: tl.constexpr):
    # X, Y are contiguous 2D (rows, K) with rows = outer * inner
    # Each program handles one row of length K (the softmax dim).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    vals = tl.load(X + row * K + offs, mask=mask, other=float("-inf")).to(tl.float32)
    row_max = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - row_max)
    denom = tl.sum(exp_vals, axis=0)
    softmax = exp_vals / denom
    sigmoid = 1.0 / (1.0 + tl.exp(-softmax))

    tl.store(Y + row * K + offs, sigmoid, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # reference: softmax over dim=1, then sigmoid. x shape (A, K, B)
        A, K, B = x.shape

        # We need softmax over the contiguous dim=1 (length K).
        # Transpose so K becomes the contiguous last dim: (A, B, K) then reshape (A*B, K).
        xt = x.permute(0, 2, 1).contiguous()  # (A, B, K)
        rows = A * B
        xf = xt.reshape(rows, K)

        yf = torch.empty((rows, K), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(K)
        _softmax_sigmoid_kernel[(rows,)](xf, yf, K, BLOCK_SIZE=BLOCK_SIZE)

        y = yf.reshape(A, B, K).permute(0, 2, 1).contiguous()
        return y
