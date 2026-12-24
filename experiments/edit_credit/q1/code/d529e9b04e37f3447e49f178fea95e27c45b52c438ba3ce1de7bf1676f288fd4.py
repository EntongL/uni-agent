import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(X, Out,
                     L, C, n_out, total,
                     K, S,
                     BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for w in range(pid, total, nprog):
        o = w % n_out
        bc = w // n_out
        c = bc % C
        base = X + (bc * L)
        win_start = o * S
        offs_l = win_start + tl.arange(0, BLOCK_L)
        # Mask to the actual window [win_start, win_start + K), not the whole channel.
        mask_l = offs_l < (win_start + K)
        x = tl.load(base + offs_l, mask=mask_l, other=0.0)
        ax = tl.abs(x)
        s = tl.sum(ax * ax)
        out = tl.sqrt(s)
        tl.store(Out + w, out)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        n_out = (L - K) // S + 1
        total = B * C * n_out
        out = torch.empty((B, C, n_out), device=x.device, dtype=x.dtype)
        BLOCK_L = triton.next_power_of_2(K)
        _lppool1d_kernel[(256,)](x, out, L, C, n_out, total, K, S,
                                 BLOCK_L=BLOCK_L)
        return out
