import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_tril_kernel(X, Out, SEQ_LEN, INPUT_SIZE,
                         BLOCK_SEQ: tl.constexpr, BLOCK_IN: tl.constexpr):
    row = tl.program_id(0)
    if row >= SEQ_LEN:
        return
    # load full row of input
    in_off = tl.arange(0, BLOCK_IN)
    x_row = tl.load(X + row * INPUT_SIZE + in_off)
    # prefix sum over previous rows: sum of x[0..row-1]
    # compute cumulative sum of all rows up to row
    # We accumulate by summing rows 0..row
    acc = tl.zeros([BLOCK_IN], dtype=X.dtype.element_ty)
    for r in range(0, row + 1):
        r_off = tl.arange(0, BLOCK_IN)
        acc += tl.load(X + r * INPUT_SIZE + r_off)
    tl.store(Out + row * INPUT_SIZE + in_off, acc)


@triton.jit
def _linear_kernel(A, W, Bias, Out, M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # W is [N, K] (out_features, in_features)
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))
    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc.to(Out.dtype.element_ty),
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

        # step 1: cumsum over dim 0, then tril
        h = torch.empty_like(x)
        _cumsum_tril_kernel[(seq_len,)](
            x, h, seq_len, input_size,
            BLOCK_SEQ=seq_len, BLOCK_IN=input_size,
        )
        # apply tril: zero out upper triangle (row < col)
        h = torch.tril(h)

        # step 2: fc1
        fc1_w = self.fc1.weight  # [128, input_size]
        fc1_b = self.fc1.bias    # [128]
        h1 = torch.empty((seq_len, 128), device=x.device, dtype=x.dtype)
        _linear_kernel[(seq_len, 128)](
            h, fc1_w, fc1_b, h1, seq_len, 128, input_size,
            BLOCK_M=seq_len, BLOCK_N=128, BLOCK_K=input_size,
            num_warps=4,
        )

        # step 3: fc2
        fc2_w = self.fc2.weight  # [seq_len, 128]
        fc2_b = self.fc2.bias    # [seq_len]
        out = torch.empty((seq_len, seq_len), device=x.device, dtype=x.dtype)
        _linear_kernel[(seq_len, seq_len)](
            h1, fc2_w, fc2_b, out, seq_len, seq_len, 128,
            BLOCK_M=seq_len, BLOCK_N=seq_len, BLOCK_K=128,
            num_warps=4,
        )
        return out
