import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(x_ptr, out_ptr,
                        S,        # seq_length
                        HF,       # half features = in_features // 2
                        F,        # full in_features
                        BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)
    pid_s = tl.program_id(2)

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = s_offs < S

    # f index in output half range
    f = pid_f

    # x layout: (B, F, S), x[b, f, s]
    # x_a = x[b, f, s], x_b = x[b, f + HF, s]
    base_a = (pid_b * F + f) * S
    base_b = (pid_b * F + (f + HF)) * S

    xa = tl.load(x_ptr + base_a + s_offs, mask=mask_s, other=0.0)
    xb = tl.load(x_ptr + base_b + s_offs, mask=mask_s, other=0.0)

    res = xa * tl.sigmoid(xb)

    # out layout flattened: (B, HF, S) contiguous -> out[b, f, s]
    base_out = (pid_b * HF + f) * S
    tl.store(out_ptr + base_out + s_offs, res, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, F, S = x.shape
        HF = F // 2
        out = torch.empty((B, HF * S), device=x.device, dtype=x.dtype)

        BLOCK_S = 64
        grid = (B, HF, triton.cdiv(S, BLOCK_S))
        _glu_flatten_kernel[grid](x, out, S, HF, F, BLOCK_S=BLOCK_S)

        return out
