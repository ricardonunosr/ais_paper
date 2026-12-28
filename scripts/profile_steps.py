"""Profile a few training steps and list host<->device syncs and the top CPU/GPU ops.

    python scripts/profile_steps.py level=L2 method=infobatch
"""

import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.argv = [sys.argv[0]] + sys.argv[1:]
from ibstudy.config import load_config  # noqa: E402
from ibstudy.data import GPUResidentPipeline, CPULoaderPipeline, load_raw  # noqa: E402
from ibstudy.models import build_model  # noqa: E402
from ibstudy.pruning import build_pruner  # noqa: E402


def main():
    cfg = load_config(None, sys.argv[1:])
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    raw = load_raw(cfg.dataset, cfg.data_root, cfg.imbalance)
    if cfg.data_on_gpu:
        pipe = GPUResidentPipeline(raw, cfg.batch_size, cfg.drop_last, cfg.channels_last, dev, 0)
    else:
        pipe = CPULoaderPipeline(raw, cfg.batch_size, cfg.num_workers, cfg.drop_last, cfg.channels_last, dev)
    model = build_model(cfg.model, raw.num_classes).to(dev)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    m = torch.compile(model) if cfg.compile else model
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    crit = torch.nn.CrossEntropyLoss(reduction="none")
    pruner = build_pruner(cfg, torch.from_numpy(raw.train_y), raw.num_classes, dev)

    def steps(n, epoch):
        idxs = pruner.plan(epoch)
        it = pipe.epoch_batches(idxs)
        for _ in range(n):
            x, y, idx = next(it)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
                per = crit(m(x), y)
            loss = pruner.loss(idx, per)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    steps(60, 0)  # warmup (+ fills scores)
    steps(30, 1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps(100, 2)
    torch.cuda.synchronize()
    print(f"100 steps: {time.perf_counter() - t0:.3f}s")

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        steps(30, 3)
        torch.cuda.synchronize()
    ka = prof.key_averages()
    syncs = [e for e in ka if "Synchronize" in e.key or e.key in ("aten::item", "aten::_local_scalar_dense", "aten::nonzero")]
    print("sync-like ops:", [(e.key, e.count) for e in syncs])
    print(ka.table(sort_by="cpu_time_total", row_limit=15))


if __name__ == "__main__":
    main()
