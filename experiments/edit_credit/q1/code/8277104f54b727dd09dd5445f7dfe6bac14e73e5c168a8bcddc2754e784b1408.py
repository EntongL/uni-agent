import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(Xp, Op,
                    M, D,
                    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    # Xp: (M, 2D) contiguous last dim 2D
    # Op: (M, D)
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    mask_m = offs_m < M
    mask_d = offs_d < D
    mask2d = mask_m[:, None] & mask_d[None, :]

    base = offs_m[:, None] * (2 * D) + offs_d[None, :]
    a = tl.load(Xp + base, mask=mask2d, other=0.0)
    b = tl.load(Xp + base + D, mask=mask2d, other=0.0)

    sig = tl.sigmoid(b)
    res = a * sig
    res = tl.exp(res)

    obase = offs_m[:, None] * D + offs_d[None, :]
    tl.store(Op + obase, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last2d = int(shape[-1])
        D = last2d // 2

        lead = torch.tensor(list(shape[:-1]), device='cpu', dtype=torch.int64)
        M = int(lead.prod().item()) if lead.numel() > 0 else 1

        out_shape = list(shape[:-1]) + [D]
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        Xf = x.view(M, 2 * D)
        Of = out.view(M, D)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(D, BLOCK_D))
        _glu_exp_kernel[grid](Xf, Of, M, D,
                              BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D)
        return out


def get_inputs():
    batch_size = 16
    seq_len = 32
    hidden_dim = 64
    return [torch.randn(batch_size, seq_len, hidden_dim)]


def get_init_inputs():
    return []
