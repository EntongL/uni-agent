import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_sum_over_axis1_kernel(
    x_ptr, out_ptr,
    seq_len, in_features,
    clamp_min_value,
    BLOCK_I: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    b = tl.program_id(0)
    f_off = tl.program_id(1) * BLOCK_F
    f_idx = f_off + tl.arange(0, BLOCK_F)
    f_mask = f_idx < in_features

    acc = tl.zeros((BLOCK_F,), dtype=x_ptr.element_ty)
    for i_start in range(0, seq_len, BLOCK_I):
        i_idx = i_start + tl.arange(0, BLOCK_I)
        i_mask = i_idx < seq_len
        mask = i_mask[:, None] & f_mask[None, :]
        x = tl.load(
            x_ptr + b * seq_len * in_features
            + i_idx[:, None] * in_features
            + f_idx[None, :],
            mask=mask,
            other=0.0,
        )
        x = tl.maximum(x, clamp_min_value)
        acc += tl.sum(x, axis=0)

    tl.store(out_ptr + b * in_features + f_idx, acc, mask=f_mask)


def _matches_sum_equation(equation, ndim):
    if not isinstance(equation, str):
        return False
    left, _, right = equation.partition("->")
    left = left.strip()
    right = right.strip()
    left_chars = "".join(c for c in left if not c.isspace())
    right_chars = "".join(c for c in right if not c.isspace())
    if len(left_chars) != ndim or len(right_chars) != 1:
        return False
    if len(set(left_chars)) != len(left_chars):
        return False
    if left_chars[0] != right_chars:
        return False
    return True


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        b, seq_len, in_features = x.shape
        out = torch.empty((b, in_features), device=x.device, dtype=x.dtype)
        BLOCK_I = max(1, triton.next_power_of_2(seq_len))
        BLOCK_F = max(1, triton.next_power_of_2(in_features))
        grid = (b, triton.cdiv(in_features, BLOCK_F))
        _clamp_min_sum_over_axis1_kernel[grid](
            x, out,
            seq_len, in_features,
            self.clamp_min_value,
            BLOCK_I=BLOCK_I,
            BLOCK_F=BLOCK_F,
            num_warps=1,
        )
        if _matches_sum_equation(self.einsum_equation, x.dim()):
            return [out]
        return torch.einsum(self.einsum_equation, torch.clamp_min(x, self.clamp_min_value))
