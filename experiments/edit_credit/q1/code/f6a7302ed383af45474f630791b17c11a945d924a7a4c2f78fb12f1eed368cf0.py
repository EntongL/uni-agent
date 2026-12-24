import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, N, M, K):
    # x shape: [N, M, K] where M is dim=1 (channel), reduce along M
    # Each program handles one (n, k) output element group
    # out shape: [N, 1, K]
    pid = tl.program_id(0)
    # Total output elements: N * K
    # Each program processes a tile of K elements for a given n
    K_TILE = 128
    num_k_tiles = K // K_TILE
    # pid maps to (n, k_tile)
    n = pid // num_k_tiles
    k_tile = pid % num_k_tiles
    k_off = k_tile * K_TILE + tl.arange(0, K_TILE)
    # Load along M dimension and find max
    # M = 128, so we can load the whole M dimension at once
    m_off = tl.arange(0, 128)
    # x index: [n, m, k] -> n * M * K + m * K + k
    x_vals = tl.load(x_ptr + n * M * K + m_off[:, None] * K + k_off[None, :])
    result = tl.max(x_vals, axis=0)
    result = tl.log2(result)
    tl.store(out_ptr + n * K + k_off, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, M, K = x.shape
        out = torch.empty((N, 1, K), dtype=x.dtype, device=x.device)
        K_TILE = 128
        num_k_tiles = K // K_TILE
        grid = (N * num_k_tiles,)
        _max_log2_kernel[grid](x, out, N, M, K)
        return out
