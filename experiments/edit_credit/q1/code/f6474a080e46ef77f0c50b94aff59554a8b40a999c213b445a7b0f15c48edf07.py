import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, B, OUT,
    Bsz, Cin, Wd, Cout, K,
    BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    offs_k = tl.arange(0, BLOCK_K)
    offs_c = tl.arange(0, BLOCK_C)
    wmask = offs_w < Wd
    kmask = offs_k < K
    cmask = offs_c < Cin

    base = pid_b * Cin * Wd

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for c in tl.static_range(0, BLOCK_C):
        # valid[c] is a scalar 0/1; cmask == (offs_c < Cin)
        wcv = tl.load(W + pid_oc * Cin * K + c * K + offs_k, mask=kmask, other=0.0)  # [K]
        wcv = tl.where(cmask, wcv, 0.0)  # zero out-of-range channels (runtime-safe)
        idxg = (offs_w - offs_k[:, None] + (K - 1))
        ing = tl.load(X + base + c * Wd + idxg,
                      mask=(wmask & (offs_w >= offs_k[:, None])
                            & (offs_w + (K - 1) - offs_k[:, None] < Wd)),
                      other=0.0)  # [K, BW]
        acc += tl.sum(ing * wcv[:, None], axis=0)

    b1 = tl.load(B + pid_oc)
    acc = acc + b1
    outptr = OUT + pid_b * Cout * Wd + pid_oc * Wd + offs_w
    tl.store(outptr, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        Bsz, Cin, Wd = x.shape
        Cout = self.transpose.out_channels
        K = self.transpose.kernel_size[0]

        x = x.contiguous()
        out1 = torch.empty((Bsz, Cout, Wd), device=x.device, dtype=x.dtype)
        out2 = torch.empty((Bsz, Cout, Wd), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        BLOCK_K = max(4, triton.next_power_of_2(K))
        BLOCK_C1 = max(4, triton.next_power_of_2(Cin))
        BLOCK_C2 = max(4, triton.next_power_of_2(Cout))
        grid1 = (Bsz, Cout, triton.cdiv(Wd, BLOCK_W))

        _conv1d_kernel[grid1](
            x, self.transpose.weight.detach(), self.transpose.bias.detach(), out1,
            Bsz, Cin, Wd, Cout, K,
            BLOCK_W=BLOCK_W, BLOCK_K=BLOCK_K, BLOCK_C=BLOCK_C1,
        )
        _conv1d_kernel[grid1](
            out1, self.conv1d.weight.detach(), self.conv1d.bias.detach(), out2,
            Bsz, Cout, Wd, Cout, K,
            BLOCK_W=BLOCK_W, BLOCK_K=BLOCK_K, BLOCK_C=BLOCK_C2,
        )
        return out2


if __name__ == "__main__":
    pass
