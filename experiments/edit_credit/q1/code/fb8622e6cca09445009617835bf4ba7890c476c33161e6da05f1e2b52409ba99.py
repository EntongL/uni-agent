import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                      eps, N, HW, C: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Replicates reference: y = F.batch_norm(x, running_stats=False) per channel
    # over the spatial plane (H*W), then out = prod over channels (dim 1, keepdim).
    #
    # x : (N, C, H, W) contiguous  ->  per channel c a contiguous spatial plane
    #     of HW elements at base = (n*C + c)*HW.
    # y[n, c, s] = (x[n, c, s] - mean_c) * invstd_c * w[c] + b[c]
    # out[n, 0, s] = y[n, 0, s] * (y[n, 1, s] * y[n, 2, s])   (torch left fold)
    #
    # Each of the 256 programs owns a fixed set of channels and loops over every
    # (n, s) element of those channels via a tl.num_programs(0) strided loop, so
    # the grid stays at 256 (well under the 65535 coreDim limit).
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    total = N * HW

    for c in range(0, C):
        if (c % num_prog) == pid:
            wc = tl.load(w_ptr + c)
            bc = tl.load(b_ptr + c)

            # pass 1: exact batch mean / inv-std of channel c (all N*HW elements)
            #          contiguous per-channel plane; mirrors PyTorch mean/var.
            s_sum = 0.0
            s_sq = 0.0
            for i in range(0, total, BLOCK_SIZE):
                o = i + tl.arange(0, BLOCK_SIZE)
                n_idx = o // HW
                s_idx = o % HW
                v = tl.load(x_ptr + (n_idx * C + c) * HW + s_idx)
                s_sum += tl.sum(v, 0)
                s_sq += tl.sum(v * v, 0)
            mean = s_sum / total
            var = s_sq / total - mean * mean
            invstd = 1.0 / tl.sqrt(tl.maximum(var, 0.0) + eps)

            # pass 2: write normalized channel c into out (channels accumulate in
            #          torch.prod's left-fold order: acc = acc * (norm * w + b)).
            for i in range(0, total, BLOCK_SIZE):
                o = i + tl.arange(0, BLOCK_SIZE)
                n_idx = o // HW
                s_idx = o % HW
                xoff = (n_idx * C + c) * HW + s_idx
                v = tl.load(x_ptr + xoff)
                y = (v - mean) * invstd * wc + bc
                if c == 0:
                    tl.store(out_ptr + n_idx * HW + s_idx, y)
                else:
                    p = tl.load(out_ptr + n_idx * HW + s_idx)
                    tl.store(out_ptr + n_idx * HW + s_idx, p * y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)

        # fixed grid of 256 programs; tiles are looped inside via num_programs(0)
        _bn2d_prod_kernel[(256,)](x, self.weight, self.bias, out,
                                  self.eps, N, HW, C=C, BLOCK_SIZE=1024)
        return out
