import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_forward_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K, clamp_min, clamp_max,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Grid over M tiles x N tiles for the first GEMM (hidden = relu(x@W1^T+b1))
    # Then each program computes its [BM, BN] hidden tile and contributes to output.
    # Output is [M, K]. We do the second GEMM: out = hidden @ W2^T + b2
    # W2 is [K, N], so out[m, k] = sum_n hidden[m, n] * W2[k, n]
    #
    # Strategy: each program handles a [BM, BN] tile of hidden (over N dim).
    # It computes hidden tile, then for the output, it needs to scatter into
    # out[m, :] which is [BM, K]. Since K can be large, we loop over K in tiles.
    # But multiple programs (different n tiles) contribute to the same out[m, k].
    # This requires atomics or a two-kernel approach.
    #
    # Simpler: two-kernel approach via a single kernel that does both GEMMs
    # for a full M tile. Each program handles BM rows of M.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # Phase 1: compute hidden = relu(x @ W1^T + b1), shape [BM, N]
    # Store to a temporary buffer (we'll use out_ptr as temp, then overwrite)
    # Actually, let's compute hidden in registers if N fits, else loop.
    # N = 256, so we can do it in one go with BN=N if N <= some limit.
    # Let's loop over N in BN chunks and accumulate the final output directly.

    # out = hidden @ W2^T + b2
    # out[m, k] = sum_n relu(x[m,:] @ W1[n,:]^T + b1[n]) * W2[k, n] + b2[k]
    # We compute out as [BM, K] by looping over n in chunks of BN.
    # For each n chunk: compute hidden_chunk [BM, BN], then out += hidden_chunk @ W2_chunk^T
    # W2_chunk is [K, BN] -> we need [BN, K] for the dot, i.e. W2_chunk^T

    acc_out = tl.zeros((BM, K), dtype=tl.float32)
    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        # Compute hidden_chunk = relu(x @ W1[offs_n,:]^T + b1[offs_n])
        h_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                             mask=m_mask[:, None], other=0.0)
            w1_tile = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :])
            h_acc += tl.dot(x_tile, tl.trans(w1_tile))
        b1_tile = tl.load(b1_ptr + offs_n)
        hidden_chunk = tl.maximum(h_acc + b1_tile[None, :], 0.0)
        # W2 is [K, N]. We need W2[:, n0:n0+BN] which is [K, BN].
        # For dot: hidden_chunk [BM, BN] @ W2_chunk^T [BN, K] -> [BM, K]
        # W2_chunk^T[n, k] = W2[k, n0 + n]
        # Load W2_chunk as [BN, K]: w2_t[n, k] = W2[k, n0+n]
        w2_tile = tl.load(w2_ptr + tl.arange(0, K)[:, None] * N + offs_n[None, :])
        # w2_tile is [K, BN], trans to [BN, K]
        acc_out += tl.dot(hidden_chunk, tl.trans(w2_tile))

    b2_tile = tl.load(b2_ptr + tl.arange(0, K))
    result = acc_out + b2_tile[None, :]
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)
    tl.store(out_ptr + offs_m[:, None] * K + tl.arange(0, K)[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.linear1 = module_dict["linear1"]
        self.linear2 = module_dict["linear2"]

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty((M, K), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 64
        BK = 32
        grid = ((M + BM - 1) // BM,)
        _fused_forward_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, N, K, self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK,
        )
        return out
