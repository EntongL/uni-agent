import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, K, O,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  H: tl.constexpr):
    pid = tl.program_id(0)
    num_o = tl.cdiv(O, BN)
    pid_m = pid // num_o
    pid_o = pid % num_o

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_o = pid_o * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    o_mask = offs_o < O

    # out = (softplus(x @ w1^T + b1) / 2) @ w2^T + b2
    # Compute in H-tiles to keep register tensors small.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h0 in range(0, H, BK):
        offs_h = h0 + tl.arange(0, BK)
        h_mask = offs_h < H
        # h_tile = softplus(x @ w1[:, h0:h0+BK]^T + b1[h0:h0+BK]) / 2  -> [BM, BK]
        h_tile = tl.zeros((BM, BK), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            k_mask = offs_k < K
            x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w1 = tl.load(w1_ptr + offs_h[None, :] * K + offs_k[:, None],
                         mask=h_mask[None, :] & k_mask[:, None], other=0.0)
            h_tile += tl.dot(x, w1)
        b1 = tl.load(b1_ptr + offs_h, mask=h_mask, other=0.0)
        h_tile += b1[None, :]
        h_tile = tl.log(1.0 + tl.exp(h_tile)) * 0.5
        # w2 tile: [BK, BN] from w2 [O, H]
        w2 = tl.load(w2_ptr + offs_o[None, :] * H + offs_h[:, None],
                     mask=o_mask[None, :] & h_mask[:, None], other=0.0)
        acc += tl.dot(h_tile, w2)
    b2 = tl.load(b2_ptr + offs_o, mask=o_mask, other=0.0)
    acc += b2[None, :]
    tl.store(out_ptr + offs_m[:, None] * O + offs_o[None, :], acc,
             mask=m_mask[:, None] & o_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M, self.output_size), device=x.device, dtype=torch.float32)

        w1 = self.fc1.weight  # [hidden, input]
        b1 = self.fc1.bias    # [hidden]
        w2 = self.fc2.weight  # [output, hidden]
        b2 = self.fc2.bias    # [output]

        BM, BN, BK = 64, 64, 64
        grid = ((M // BM + (1 if M % BM else 0)) * (self.output_size // BN + (1 if self.output_size % BN else 0)),)
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, self.input_size, self.output_size,
                            BM=BM, BN=BN, BK=BK, H=self.hidden_size)
        return out
