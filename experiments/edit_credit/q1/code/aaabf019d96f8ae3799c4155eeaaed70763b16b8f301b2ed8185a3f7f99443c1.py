import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_transpose_none_kernel(
    in_ptr, t_ptr, out_ptr,
    B, C,
    BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    b_base = pid_b * BLOCK_B
    c_base = pid_c * BLOCK_C
    b_off = b_base + tl.arange(0, BLOCK_B)
    c_off = c_base + tl.arange(0, BLOCK_C)
    c_col = c_off[:, None]
    b_row = b_off[None, :]
    src_off = c_col * B + b_row
    mask_c = (c_off < C)[:, None]
    mask_b = (b_off < B)[None, :]
    mask = mask_c & mask_b
    in_vals = tl.load(in_ptr + src_off, mask=mask, other=0.0)
    t_vals = tl.load(t_ptr + src_off, mask=mask, other=0.0)
    logt = tl.log(tl.where(mask & (t_vals > 0), t_vals, 1.0))
    res = t_vals * (logt - in_vals)
    store_off = b_row * C + c_col
    tl.store(out_ptr + store_off, res, mask=mask)


@triton.jit
def _kl_transpose_scalar_kernel(
    in_ptr, t_ptr, out_ptr,
    B, C, numel,
    BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # partial per-program sum into out (used as workspace), then host reduces
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    b_base = pid_b * BLOCK_B
    c_base = pid_c * BLOCK_C
    b_off = b_base + tl.arange(0, BLOCK_B)
    c_off = c_base + tl.arange(0, BLOCK_C)
    c_col = c_off[:, None]
    b_row = b_off[None, :]
    src_off = c_col * B + b_row
    mask_c = (c_off < C)[:, None]
    mask_b = (b_off < B)[None, :]
    mask = mask_c & mask_b
    in_vals = tl.load(in_ptr + src_off, mask=mask, other=0.0)
    t_vals = tl.load(t_ptr + src_off, mask=mask, other=0.0)
    logt = tl.log(tl.where(mask & (t_vals > 0), t_vals, 1.0))
    res = t_vals * (logt - in_vals)
    acc = tl.sum(tl.where(mask, res, 0.0))
    # write partial to out[pid_b * num_cblocks + pid_c] handled by host layout;
    # simpler: store full tile to out workspace then host sums. Instead store scalar
    # at a flat index computed by host-provided base.
    idx = pid_b * tl.cdiv(C, BLOCK_C) + pid_c
    tl.store(out_ptr + idx, acc)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        C, B = input_log_prob.shape
        dev = input_log_prob.device
        red = self.reduction

        if red == "none":
            out = torch.empty((B, C), device=dev, dtype=input_log_prob.dtype)
            BLOCK_C = triton.next_power_of_2(max(1, C))
            BLOCK_B = 64
            grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C))
            _kl_transpose_none_kernel[grid](input_log_prob, target_prob, out, B, C,
                                            BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
            return out

        # mean / sum reductions: compute none-tile then reduce on host via partials
        BLOCK_C = triton.next_power_of_2(max(1, C))
        BLOCK_B = 64
        nb_b = triton.cdiv(B, BLOCK_B)
        nb_c = triton.cdiv(C, BLOCK_C)
        partials = torch.empty((nb_b * nb_c,), device=dev, dtype=input_log_prob.dtype)
        _kl_transpose_scalar_kernel[(nb_b, nb_c)](input_log_prob, target_prob, partials,
                                                  B, C, B * C,
                                                  BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
        total = partials.sum()
        if red == "sum":
            return total
        # mean (default)
        return total / (B * C)
