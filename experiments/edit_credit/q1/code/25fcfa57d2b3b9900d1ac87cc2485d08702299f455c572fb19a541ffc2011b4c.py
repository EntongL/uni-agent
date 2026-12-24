import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr,
    out_ptr,
    rows,
    D,
    BLOCK_C: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for row in range(pid, rows, num_progs):
        offs = tl.arange(0, BLOCK_C)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=float("-inf"))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        lse = tl.log(tl.sum(e, axis=0))
        logsoftmax = x - m - lse
        tl.store(out_ptr + row * D + offs, tl.abs(logsoftmax), mask=mask)


def _dump(x, out):
    try:
        p = "/workspace/var/runs/qwen38-27b-cudallm-formal-h2/episodes/cudallm_level2_LogSoftmax_abs-ceb385b1e0e3439c815af7c9d87cd01f/output/probe.txt"
        with open(p, "w") as f:
            f.write(f"shape={tuple(x.shape)} stride={tuple(x.stride())} dtype={x.dtype} contig={x.is_contiguous()}\n")
            ref = torch.abs(F.log_softmax(x, dim=1))
            f.write("ref[0,0,0,:4]=" + str(ref[0, 0, 0, :4].tolist()) + "\n")
            f.write("out[0,0,0,:4]=" + str(out[0, 0, 0, :4].tolist()) + "\n")
            f.write("ref[0,1,0,:4]=" + str(ref[0, 1, 0, :4].tolist()) + "\n")
            f.write("out[0,1,0,:4]=" + str(out[0, 1, 0, :4].tolist()) + "\n")
            f.write("maxdiff=" + str((out - ref).abs().max().item()) + "\n")
    except Exception as e:
        try:
            with open(p, "a") as f:
                f.write(f"dump error: {e}\n")
        except Exception:
            pass


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        D = x.shape[1]
        rows = x.numel() // D
        BLOCK_C = triton.next_power_of_2(D)
        _logsoftmax_abs_kernel[(256,)](
            x,
            out,
            rows,
            D,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        torch.npu.synchronize()
        _dump(x, out)
        return out
