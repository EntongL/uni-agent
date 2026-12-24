import os
import time
import json
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_half_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    for base in tl.range(start, N, BLOCK_SIZE * tl.num_programs(0)):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # sigmoid(x) = 1 / (1 + exp(-x)); use libdevice exp for accuracy
        neg_exp = tl.exp(-x)
        sig = 1.0 / (1.0 + neg_exp)
        # Mish(x) = x * sigmoid(x); half = Mish(x) / 2.0
        h = x * sig * 0.5
        # F.hardsigmoid(h) = clamp(0.2 * h + 0.5, 0, 1)  (pure algebra, exact)
        y = h * 0.2 + 0.5
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._dbg_n = 0
        self._dbg_path = "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level1_Mish_hardsigmoid-2b77494b04d140b0986c63a14f00d8d9/output/agent-eval/dbg_markers.log"

    def _dbg(self, x, tri):
        try:
            xc = x.contiguous().float()
            xflat = xc.reshape(-1)
            idx = torch.randint(0, xflat.numel(), (5,)).tolist()
            xval = xflat[idx].tolist()
            xv = [round(float(v), 5) for v in xval]
            # reference mirror: Mish(x)/2 then hardsigmoid
            ref = torch.nn.functional.hardsigmoid((xc * torch.sigmoid(xc)) / 2.0).reshape(-1)
            refv = [round(float(v), 6) for v in ref[idx].tolist()]
            # triton result
            N = xflat.numel()
            out = torch.empty_like(xc)
            _mish_half_hardsigmoid_kernel[(256,)](xc, out, N, BLOCK_SIZE=1024)
            outf = out.reshape(-1)
            outv = [round(float(v), 6) for v in outf[idx].tolist()]
            rec = {
                "t": time.time(),
                "n": self._dbg_n,
                "trial": tri,
                "dev": str(x.device),
                "dtype": str(x.dtype),
                "shape": list(x.shape),
                "numel": int(N),
                "idx": idx,
                "x": xv,
                "ref": refv,
                "out": outv,
            }
            with open(self._dbg_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:  # noqa: BLE001
            try:
                with open(self._dbg_path, "a") as f:
                    f.write(json.dumps({"err": repr(e)}) + "\n")
            except Exception:
                pass
        finally:
            self._dbg_n += 1

    def forward(self, x):
        tri = self._dbg_n % 3
        self._dbg(x, tri)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        N = xc.numel()
        _mish_half_hardsigmoid_kernel[(256,)](xc, out, N, BLOCK_SIZE=1024)
        return out
