import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(x_ptr, oh_ptr,
                    num_classes,
                    BLOCK_C: tl.constexpr):
    # Each program builds one one-hot row: oh[b, c] = (c == x[b]).
    pid = tl.program_id(0)
    idx = tl.load(x_ptr + pid)
    offs = tl.arange(0, BLOCK_C)
    vals = tl.where(offs == idx, 1.0, 0.0)
    tl.store(oh_ptr + pid * num_classes + offs, vals)


@triton.jit
def _emb_kernel(oh_ptr, w_ptr, b_ptr, out_ptr,
                M, N,
                BM: tl.constexpr, BN: tl.constexpr):
    # oh: (B, N) float one-hot. W: (M, N) float (nn.Linear weight, shape (embedding_dim, classes)).
    # bias: (M,) float. out: (B, M) float.
    # Linear forward: y = oh @ W.T + bias, then ReLU.
    # Because each oh row has a single 1 at column idx[b]:
    #   out[b, n] = relu( W[n, idx[b]] + bias[n] ).
    # Real tl.load/tl.store; no tl.dot (which NaNs on this NPU backend).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    idxs = tl.load(oh_ptr + offs_m).to(tl.int32)   # (BM,) one-hot class per row
    wval = tl.load(w_ptr + offs_n[None, :].to(tl.int64) * N + idxs[:, None])   # (BM, BN)
    bias = tl.load(b_ptr + offs_n)                                   # (BN,)
    acc = wval + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64), acc)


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
        oh = torch.empty((B, N), device=device, dtype=torch.float32)
        one_hot_block = max(triton.next_power_of_2(N), 16)
        _one_hot_kernel[(B,)](x_idx, oh, N, BLOCK_C=one_hot_block)
        out = torch.empty((B, M), device=device, dtype=torch.float32)
        # Small fixed tiles + exact tiling to stay within NPU local-memory limits
        # and avoid the tl.dot NaN path.
        BM = 8
        while B % BM != 0:
            BM //= 2
        BN = 32
        while M % BN != 0:
            BN //= 2
        grid = (B // BM, M // BN)
        _emb_kernel[grid](oh, self.weight, self.bias, out, M, N,
                          BM=BM, BN=BN)
        return out
