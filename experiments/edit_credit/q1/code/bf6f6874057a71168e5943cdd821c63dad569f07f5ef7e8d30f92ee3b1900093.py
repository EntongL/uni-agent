import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_kernel(idx_ptr, w_ptr, b_ptr, out_ptr,
                M, N,
                BN: tl.constexpr):
    # One program per output element (b, n).
    #   idx_ptr[b] = one-hot class index for row b (int64)
    #   w_ptr[n*N + c] = W[n, c]  (nn.Linear weight, shape (M, N))
    #   b_ptr[n] = bias[n]
    #   out_ptr[b*M + n] = relu( W[n, idx[b]] + bias[n] )
    pid = tl.program_id(0)
    n = pid % M
    b = pid // M
    idx = tl.load(idx_ptr + b)                       # scalar int64 one-hot class
    wval = tl.load(w_ptr + n * N + idx)              # scalar float weight W[n, idx[b]]
    bias = tl.load(b_ptr + n)                        # scalar float bias[n]
    val = wval + bias
    val = tl.maximum(val, 0.0)                       # ReLU
    tl.store(out_ptr + b * M + n, val)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(embedding_dim, classes, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(embedding_dim, dtype=torch.float32))

    def forward(self, x):
        device = x.device
        B = x.shape[0]
        N = self.classes
        M = self.embedding_dim
        x_idx = x.long().contiguous()
        # One-hot (B, N) in float32 (no Triton int/float race), class index per row (B,) int64.
        oh = F.one_hot(x_idx, num_classes=N).float().contiguous()
        idx = oh.argmax(dim=1).long().contiguous()
        out = torch.empty((B, M), device=device, dtype=torch.float32)
        _emb_kernel[(B * M,)](idx, self.weight, self.bias, out, M, N,
                              BN=max(16, triton.next_power_of_2(N)))
        return out
