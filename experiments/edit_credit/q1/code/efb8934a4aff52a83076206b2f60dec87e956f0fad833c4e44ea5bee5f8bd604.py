import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_tril_kernel(X, Out, SEQ_LEN, INPUT_SIZE,
                         BLOCK_IN: tl.constexpr):
    row = tl.program_id(0)
    if row >= SEQ_LEN:
        return
    in_off = tl.arange(0, BLOCK_IN)
    acc = tl.zeros([BLOCK_IN], dtype=X.dtype.element_ty)
    for r in range(0, row + 1):
        acc += tl.load(X + r * INPUT_SIZE + in_off)
    # apply tril: zero out columns greater than row
    acc = tl.where(in_off <= row, acc, 0.0)
    tl.store(Out + row * INPUT_SIZE + in_off, acc)


@triton.jit
def _fused_fc1_fc2_kernel(H, W1, B1, W2, B2, Out,
                          SEQ_LEN, INPUT_SIZE, HIDDEN,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    # H: [SEQ_LEN, INPUT_SIZE]  (already cumsum+tril)
    # W1: [HIDDEN, INPUT_SIZE], B1: [HIDDEN]
    # W2: [SEQ_LEN, HIDDEN],    B2: [SEQ_LEN]
    # Out: [SEQ_LEN, SEQ_LEN]
    # h1 = H @ W1^T + B1   -> [SEQ_LEN, HIDDEN]
    # out = h1 @ W2^T + B2 -> [SEQ_LEN, SEQ_LEN]
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < SEQ_LEN
    mask_n = offs_n < SEQ_LEN

    # compute h1 = H @ W1^T + B1  (full, since HIDDEN fits in BLOCK)
    offs_k1 = tl.arange(0, BLOCK_K)
    h = tl.load(H + offs_m[:, None] * INPUT_SIZE + offs_k1[None, :],
                mask=mask_m[:, None], other=0.0)
    w1 = tl.load(W1 + tl.arange(0, HIDDEN)[:, None] * INPUT_SIZE + offs_k1[None, :],
                 mask=(tl.arange(0, HIDDEN) < HIDDEN)[:, None], other=0.0)
    h1 = tl.dot(h, tl.trans(w1))
    b1 = tl.load(B1 + tl.arange(0, HIDDEN))
    h1 = h1 + b1[None, :]

    # out = h1 @ W2^T + B2
    offs_k2 = tl.arange(0, HIDDEN)
    w2 = tl.load(W2 + offs_n[:, None] * HIDDEN + offs_k2[None, :],
                 mask=mask_n[:, None], other=0.0)
    acc = tl.dot(h1, tl.trans(w2))
    b2 = tl.load(B2 + offs_n, mask=mask_n, other=0.0)
    acc = acc + b2[None, :]
    tl.store(Out + offs_m[:, None] * SEQ_LEN + offs_n[None, :],
             acc.to(Out.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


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

        h = torch.empty_like(x)
        _cumsum_tril_kernel[(seq_len,)](
            x, h, seq_len, input_size,
            BLOCK_IN=input_size,
        )

        out = torch.empty((seq_len, seq_len), device=x.device, dtype=x.dtype)
        _fused_fc1_fc2_kernel[(1,)](
            h, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            seq_len, input_size, 128,
            BLOCK_M=seq_len, BLOCK_N=seq_len, BLOCK_K=input_size,
            num_warps=4,
        )
        return out
