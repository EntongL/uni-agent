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
def _kl_transpose_partial_kernel(
    in_ptr, t_ptr, part_ptr,
    B, C, NBC,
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
    acc = tl.sum(tl.where(mask, res, 0.0))
    tl.store(part_ptr + pid_b * NBC + pid_c, acc)


@triton.jit
def _finalize_kernel(
    part_ptr, out_ptr, NP, NMEAN, is_mean,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    m = offs < NP
    vals = tl.load(part_ptr + offs, mask=m, other=0.0)
    tot = tl.sum(vals)
    if is_mean:
        tot = tot / NMEAN
    tl.store(out_ptr, tot)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        C, B = input_log_prob.shape
        dev = input_log_prob.device
        dt = input_log_prob.dtype
        red = self.reduction

        if red == "none":
            out = torch.empty((B, C), device=dev, dtype=dt)
            BLOCK_C = max(16, triton.next_power_of_2(C))
            BLOCK_B = 64
            grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C))
            _kl_transpose_none_kernel[grid](input_log_prob, target_prob, out, B, C,
                                            BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
            return out

        BLOCK_C = max(16, triton.next_power_of_2(C))
        BLOCK_B = 64
        nb_b = triton.cdiv(B, BLOCK_B)
        nb_c = triton.cdiv(C, BLOCK_C)
        part = torch.empty((nb_b * nb_c,), device=dev, dtype=dt)
        _kl_transpose_partial_kernel[(nb_b, nb_c)](input_log_prob, target_prob, part,
                                                   B, C, nb_c,
                                                   BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
        NP = nb_b * nb_c
        out1 = torch.empty((1,), device=dev, dtype=dt)
        is_mean = 1 if (red != "sum") else 0
        _finalize_kernel[(1,)](part, out1, NP, B * C, is_mean,
                               BLOCK=triton.next_power_of_2(max(1, NP)))
        return out1[0]
