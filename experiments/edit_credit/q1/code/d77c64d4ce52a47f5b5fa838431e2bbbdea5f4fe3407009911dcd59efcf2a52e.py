import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_row_kernel(
    X,   # (B, F, S) contiguous ; F = 2*F2
    Y,   # (B, F2*S) contiguous
    F, F2, S,
    BLOCK_S: tl.constexpr,
):
    i = tl.program_id(0)   # batch row
    j = tl.program_id(1)   # which half-channel slice in [0, F2)

    s = tl.arange(0, BLOCK_S)          # 0..S-1  (BLOCK_S == S)
    smask = s < S

    # L = x[i, j,     s]  flat = i*(F*S) + j*S + s
    # R = x[i, j+F2,  s]  flat = i*(F*S) + (j+F2)*S + s
    baseL = i * (F * S) + j * S
    baseR = i * (F * S) + (j + F2) * S

    L = tl.load(X + baseL + s, mask=smask, other=0.0)
    R = tl.load(X + baseR + s, mask=smask, other=0.0)

    out = tl.sigmoid(L) * R

    # Y[i, j*S + s] flat = i*(F2*S) + j*S + s
    baseY = i * (F2 * S) + j * S
    tl.store(Y + baseY + s, out, mask=smask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        xc = x.contiguous()
        B, F, S = xc.shape
        F2 = F // 2
        Y = torch.empty((B, F2 * S), device=xc.device, dtype=xc.dtype)

        # S is a multiple of a launchable block; pick next_pow2 covering S, cap sane.
        BLOCK_S = max(16, triton.next_power_of_2(int(S)))
        grid = (B, F2)
        _glu_flatten_row_kernel[grid](
            xc, Y,
            F, F2, S,
            BLOCK_S=BLOCK_S,
        )
        return Y


batch_size = 32
in_features = 64
seq_length = 128


def get_inputs():
    x = torch.randn(batch_size, in_features, seq_length)
    return [x]


def get_init_inputs():
    return [in_features]
