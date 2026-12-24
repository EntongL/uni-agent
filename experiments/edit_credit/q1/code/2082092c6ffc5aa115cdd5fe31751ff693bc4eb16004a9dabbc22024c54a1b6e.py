import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(
    x_ptr,
    out_ptr,
    C,
    L,
    K,
    S,
    Lp,
    norm_type,
    BLOCK_O: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base = x_ptr + b * C * L + c * L
    out_base = out_ptr + b * C * Lp + c * Lp

    for o0 in range(0, Lp, BLOCK_O):
        offs_o = o0 + tl.arange(0, BLOCK_O)
        offs_k = tl.arange(0, BLOCK_K)
        offs_l = offs_o[:, None] * S + offs_k[None, :]
        in_win = (offs_l >= 0) & (offs_l < L)
        vals = tl.load(base + offs_l, mask=in_win, other=0.0)
        if norm_type == 1:
            acc = tl.sum(tl.abs(vals), 1)
        elif norm_type == 2:
            acc = tl.sqrt(tl.sum(vals * vals, 1))
        else:
            av = tl.abs(vals)
            av = tl.where(av > 0.0, av, 1.0)
            acc = tl.sum(tl.exp(norm_type * tl.log(av)), 1)
            acc = tl.exp(acc / norm_type)
        tl.store(out_base + offs_o, acc, mask=offs_o < Lp)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = int(norm_type)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        Lp = (L - K) // S + 1
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_O = 32
        _lppool1d_kernel[(B * C,)](
            x,
            out,
            C,
            L,
            K,
            S,
            Lp,
            self.norm_type,
            BLOCK_O=BLOCK_O,
            BLOCK_K=BLOCK_K,
        )
        return out
