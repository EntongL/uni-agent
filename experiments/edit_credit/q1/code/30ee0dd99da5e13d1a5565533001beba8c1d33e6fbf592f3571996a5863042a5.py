import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < M
    row = tl.load(X + m[:, None] * N + tl.arange(0, BLOCK_N)[None, :],
                  mask=m_mask[:, None], other=float('-inf'))
    x_max = tl.max(row, axis=1)
    shifted = row - x_max[:, None]
    exp = tl.exp(shifted)
    logsumexp = tl.log(tl.sum(exp, axis=1))
    log_softmax = shifted - logsumexp[:, None]
    out = log_softmax * log_softmax
    tl.store(Out + m[:, None] * N + tl.arange(0, BLOCK_N)[None, :], out,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _logsoftmax_pow_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=N)
        return out
