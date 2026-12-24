import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, Out,
                  SEQ_LEN, INPUT_SIZE,
                  HIDDEN: tl.constexpr,
                  BLOCK_IN: tl.constexpr,
                  BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    if row >= SEQ_LEN:
        return
    in_off = tl.arange(0, BLOCK_IN)
    # cumsum over rows 0..row, then tril (zero out columns > row)
    acc = tl.zeros([BLOCK_IN], dtype=X.dtype.element_ty)
    for r in range(0, row + 1):
        acc += tl.load(X + r * INPUT_SIZE + in_off)
    h = tl.where(in_off <= row, acc, 0.0)
    h32 = h.to(tl.float32)
    # fc1: h1 = h @ W1^T + b1  (HIDDEN,)
    offs_h = tl.arange(0, HIDDEN)
    w1 = tl.load(W1 + offs_h[:, None] * INPUT_SIZE + in_off[None, :]).to(tl.float32)
    h1 = tl.sum(h32[None, :] * w1, axis=1)
    b1 = tl.load(B1 + offs_h).to(tl.float32)
    h1 = h1 + b1
    # fc2: out = h1 @ W2^T + b2  (SEQ_LEN,)
    offs_n = tl.arange(0, BLOCK_N)
    w2 = tl.load(W2 + offs_n[:, None] * HIDDEN + offs_h[None, :]).to(tl.float32)
    out = tl.sum(h1[None, :] * w2, axis=1)
    b2 = tl.load(B2 + offs_n).to(tl.float32)
    out = out + b2
    tl.store(Out + row * SEQ_LEN + offs_n, out.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, seq_len):
        super().__init__()
        self.input_size = input_size
        self.seq_len = seq_len
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, seq_len)

    def forward(self, x):
        x = x.contiguous()
        seq_len = self.seq_len
        input_size = self.input_size
        out = torch.empty((seq_len, seq_len), device=x.device, dtype=x.dtype)
        _fused_kernel[(seq_len,)](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            seq_len, input_size,
            HIDDEN=128, BLOCK_IN=input_size, BLOCK_N=seq_len,
            num_warps=4,
        )
        return out
