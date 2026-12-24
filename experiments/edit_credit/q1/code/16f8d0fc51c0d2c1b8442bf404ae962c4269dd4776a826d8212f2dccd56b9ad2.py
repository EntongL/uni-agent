import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M,
                  BM: tl.constexpr):
    # x: [M, 10], w1: [5, 10], b1: [5]
    # w2: [1, 5], b2: [1]
    # out: [M, 1, 1]
    # h1 = x @ w1.T + b1  -> [M, 5]
    # h2 = h1 @ w2.T + b2 -> [M, 1]
    # result = relu(h2) * relu(h2)  (bmm of [M,1,1] with itself)

    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # Load x: [BM, 10]
    offs_k1 = tl.arange(0, 10)
    x = tl.load(x_ptr + offs_m[:, None] * 10 + offs_k1[None, :],
                mask=m_mask[:, None], other=0.0)

    # Load w1: [5, 10], b1: [5]
    offs_n1 = tl.arange(0, 5)
    w1 = tl.load(w1_ptr + offs_n1[:, None] * 10 + offs_k1[None, :])
    b1 = tl.load(b1_ptr + offs_n1)

    # h1 = x @ w1.T + b1 -> [BM, 5]
    h1 = tl.sum(x[:, None, :] * w1[None, :, :], axis=2) + b1[None, :]

    # Load w2: [1, 5], b2: [1]
    offs_k2 = tl.arange(0, 5)
    w2 = tl.load(w2_ptr + offs_k2)  # [5]
    b2 = tl.load(b2_ptr)

    # h2 = h1 @ w2.T + b2 -> [BM, 1]
    h2 = tl.sum(h1 * w2[None, :], axis=1) + b2

    # relu + bmm: result = max(h2, 0) * max(h2, 0)
    h2 = tl.maximum(h2, 0.0)
    result = h2 * h2

    # Store to out: [M, 1, 1], flattened as [M]
    tl.store(out_ptr + offs_m, result, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.linear1 = torch.nn.Linear(10, 5)
        self.linear2 = torch.nn.Linear(5, 1)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M, 1, 1), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, 32),)
        _fused_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias,
            out, M, BM=32,
        )
        return out
