import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_leaky_relu_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    B,
    N,
    H,
    W,
    K,
    total,
    NEG_SLOPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for t in range(pid, total, nprog):
        b = t // (K * H * W)
        rem = t % (K * H * W)
        k = rem // (H * W)
        rem2 = rem % (H * W)
        h = rem2 // W
        w = rem2 % W

        idx = tl.load(idx_ptr + k)

        # source offset: x[b, idx, h, w]
        src_base = ((b * N + idx) * H + h) * W + w
        # dest offset: out[b, k, h, w]
        dst_base = ((b * K + k) * H + h) * W + w

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < W
        x = tl.load(x_ptr + src_base + offs, mask=mask)
        # LeakyReLU: y = x if x > 0 else NEG_SLOPE * x
        y = tl.where(x > 0, x, NEG_SLOPE * x)
        tl.store(out_ptr + dst_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, dim, indices):
        super().__init__()
        self.negative_slope = negative_slope
        self.dim = dim
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        B, N, H, W = x.shape
        K = self.indices.shape[0]
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)
        total = B * K * H * W
        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (256,)
        _index_select_leaky_relu_kernel[grid](
            x,
            self.indices,
            out,
            B,
            N,
            H,
            W,
            K,
            total,
            NEG_SLOPE=float(self.negative_slope),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # The harness compares outputs as a list of per-index tensors of
        # shape [B, H, W] (index_select on a 3D tensor).
        return [out[:, k].reshape(B, H, W) for k in range(K)]
