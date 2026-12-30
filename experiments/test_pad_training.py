"""Set network trained for the test pad and on random pads with the same number of records: Table S-XXVI."""
import numpy as np
import torch

from puffsplat import virtual_pads as vp
from puffsplat.paths import CACHE
from puffsplat.set_network import sample, stack, train

from .common import RECORDS, W, calibrate, ev, network_ap, networks, search_wind_pose, write_table

FILES, EPOCHS = {"24": 12, "22": 12}, 10


def make_file(path, P0, seed, week22):
    """480 records with the layout and the wind of the test pad. For METEC 2022, 40 % of the batches keep only the maximum."""
    vp.set_wind_bank(P0["UV"].numpy(), P0["hr"][:P0["T"]])
    src, sen = P0["S"].numpy(), P0["R"].numpy().mean(1)
    rng, out = np.random.default_rng(seed), []
    for _ in range(60):
        samples, maximum = [], week22 and rng.random() < 0.4
        for _ in range(8):
            level = rng.uniform(0.6, 1.5)
            P = vp.virtual_record(rng, 6 * W, src, sen, {n: v * level for n, v in vp.ERRORS.items()}, rotate=False)
            if maximum:
                P["op"], P["Y"], P["M"] = "max", P["Y"].amax(1, keepdim=True), P["M"][:, :1]
            elif rng.random() < 0.3:
                P["M"][:, rng.integers(0, len(sen))] = 0
            samples.append(sample(P))
        out.append(stack(samples))
    torch.save(out, path)


if __name__ == "__main__":
    T, rows = ev.metered(), []
    for pad, count in FILES.items():
        P0, files = RECORDS[pad](), []
        for i in range(count):
            files.append(str(CACHE / "virtual" / f"pad_{pad}_{i:02d}.pt"))
            if not (CACHE / "virtual" / f"pad_{pad}_{i:02d}.pt").exists():
                make_file(files[-1], P0, 7000 + i, pad == "22")
        if not (CACHE / f"set_pad_{pad}_0.pt").exists():
            train(files, EPOCHS, name=f"set_pad_{pad}")
        for k in ("22", "M") if pad == "22" else (pad,):
            P = RECORDS[k]()
            wind = calibrate(P, search_wind_pose(P))
            for name, file in (("Test pad", f"set_pad_{pad}"), ("Random pads", "set_random_pads")):
                nets = networks(file, (0,))
                rows.append(dict(record=k, training=name, calibrated=network_ap(T, k, P, nets, wind), recorded=network_ap(T, k, P, nets)))
                print(rows[-1], flush=True)
    write_table("table_S26_test_pad_training", rows, ["record", "training"])
