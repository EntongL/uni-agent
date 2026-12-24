import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x, w, bias, out, N, Out,
                   BLOCK_X: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: (M, N) input, w: (Out, N) weight (nn.Linear weight is out x in)
    # out: (M, Out)
    pid = tl.program_id(0)
    num_n_blocks = Out // BLOCK_N
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    M = x.shape[0]
    m_off = pid_m * BLOCK_X + tl.arange(0, BLOCK_X)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = m_off < M

    x_ptr = x + m_off[:, None] * N
    w_ptr = w + n_off[None, :] * N

    acc = tl.zeros((BLOCK_X, BLOCK_N), dtype=tl.float32)
    for k in range(0, N):
        x_val = tl.load(x_ptr + k, mask=m_mask, other=0.0)
        w_val = tl.load(w_ptr + k)
        acc += x_val[:, None] * w_val[None, :]

    bias_val = tl.load(bias + n_off)
    result = acc + bias_val[None, :]

    out_ptr = out + m_off[:, None] * Out + n_off[None, :]
    tl.store(out_ptr, result, mask=m_mask[:, None])


@triton.jit
def _outer_relu_kernel(x1l, x2l, out, Out,
                       BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    b = tl.program_id(0)
    i_block = tl.program_id(1)
    j_block = tl.program_id(2)

    i_off = i_block * BLOCK_I + tl.arange(0, BLOCK_I)
    j_off = j_block * BLOCK_J + tl.arange(0, BLOCK_J)

    i_mask = i_off < Out
    j_mask = j_off < Out

    x1_val = tl.load(x1l + b * Out + i_off, mask=i_mask, other=0.0)
    x2_val = tl.load(x2l + b * Out + j_off, mask=j_mask, other=0.0)

    result = tl.maximum(x1_val[:, None] * x2_val[None, :], 0.0)

    out_ptr = out + (b * Out + i_off[:, None]) * Out + j_off[None, :]
    tl.store(out_ptr, result, mask=i_mask[:, None] & j_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()
        self.out_features = out_features
        self.in_features1 = in_features1
        self.in_features2 = in_features2

    def forward(self, x1, x2):
        M = x1.shape[0]
        Out = self.out_features
        N1 = self.in_features1
        N2 = self.in_features2

        x1l = torch.empty((M, Out), device=x1.device, dtype=torch.float32)
        x2l = torch.empty((M, Out), device=x2.device, dtype=torch.float32)

        BLOCK_N1 = 32
        BLOCK_M1 = 32
        grid1 = ((M // BLOCK_M1) * (Out // BLOCK_N1),)
        _linear_kernel[(grid1,)](
            x1, self.conv1.weight, self.conv1.bias, x1l,
            N1, Out, BLOCK_X=BLOCK_M1, BLOCK_N=BLOCK_N1,
        )

        BLOCK_N2 = 32
        BLOCK_M2 = 32
        grid2 = ((M // BLOCK_M2) * (Out // BLOCK_N2),)
        _linear_kernel[(grid2,)](
            x2, self.conv2.weight, self.conv2.bias, x2l,
            N2, Out, BLOCK_X=BLOCK_M2, BLOCK_N=BLOCK_N2,
        )

        out = torch.empty((M, Out, Out), device=x1.device, dtype=torch.float32)
        BLOCK_I = 32
        BLOCK_J = 32
        grid3 = (M, Out // BLOCK_I, Out // BLOCK_J)
        _outer_relu_kernel[(grid3,)](
            x1l, x2l, out, Out,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )

        return out
