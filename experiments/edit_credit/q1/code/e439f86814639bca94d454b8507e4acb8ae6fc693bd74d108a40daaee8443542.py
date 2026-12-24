import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_tril_fc1_kernel(X, W1, B1, H1,
                            SEQ_LEN, INPUT_SIZE,
                            HIDDEN: tl.constexpr,
                            BLOCK_IN: tl.constexpr):
    row = tl.program_id(0)
    if row >= SEQ_LEN:
        return
    in_off = tl.arange(0, BLOCK_IN)
    acc = tl.zeros([BLOCK_IN], dtype=X.dtype.element_ty)
    for r in range(0, row + 1):
        acc += tl.load(X + r * INPUT_SIZE + in_off)
    acc = tl.where(in_off <= row, acc, 0.0)

    offs_h = tl.arange(0, HIDDEN)
    w1 = tl.load(W1 + offs_h[:, None] * INPUT_SIZE + in_off[None, :])
    h1_row = tl.dot(tl.reshape(acc, (1, BLOCK_IN)), tl.trans(w1))
    b1 = tl.load(B1 + offs_h)
    h1_row = tl.reshape(h1_row, (HIDDEN,)) + b1
    tl.store(H1 + row * HIDDEN + offs_h, h1_row)


@triton.jit
def _fc2_kernel(H1, W2, B2, Out,
                SEQ_LEN,
                HIDDEN: tl.constexpr,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HIDDEN)
    a = tl.load(H1 + offs_m[:, None] * HIDDEN + offs_k[None, :])
    w = tl.load(W2 + offs_n[:, None] * HIDDEN + offs_k[None, :])
    acc = tl.dot(a, tl.trans(w))
    b2 = tl.load(B2 + offs_n)
    acc = acc + b2[None, :]
    tl.store(Out + offs_m[:, None] * SEQ_LEN + offs_n[None, :],
             acc.to(Out.dtype.element_ty))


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

        h1 = torch.empty((seq_len, 128), device=x.device, dtype=x.dtype)
        _cumsum_tril_fc1_kernel[(seq_len,)](
            x, self.fc1.weight, self.fc1.bias, h1,
            seq_len, input_size,
            HIDDEN=128, BLOCK_IN=input_size,
        )

        out = torch.empty((seq_len, seq_len), device=x.device, dtype=x.dtype)
        _fc2_kernel[(1,)](
            h1, self.fc2.weight, self.fc2.bias, out,
            seq_len,
            HIDDEN=128,
            BLOCK_M=seq_len, BLOCK_N=seq_len,
            num_warps=4,
        )
        return out
