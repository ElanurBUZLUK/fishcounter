#!/usr/bin/env python3
import os
import shutil
import yaml
import logging
from config import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR   = config.get("dataset.root", "datasets")
TARGET_DIR = config.get("dataset.output_path", "merged_dataset")
SUBSETS    = config.get("dataset.subsets", ["train", "valid", "test"])
ALL_NAMES  = ["fish"]

def main():
    if os.path.exists(TARGET_DIR):
        shutil.rmtree(TARGET_DIR)
    for split in SUBSETS:
        os.makedirs(os.path.join(TARGET_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(TARGET_DIR, split, "labels"), exist_ok=True)
    logger.info(f"🎯 Output ready: {TARGET_DIR}/{{{','.join(SUBSETS)}}}/{{images,labels}}")

    ds_folders = [
        os.path.join(ROOT_DIR, d)
        for d in os.listdir(ROOT_DIR)
        if os.path.isdir(os.path.join(ROOT_DIR, d))
    ]
    for ds in ds_folders:
        ds_name = os.path.basename(ds)
        for split in SUBSETS:
            img_in = os.path.join(ds, split, "images")
            lbl_in = os.path.join(ds, split, "labels")
            if not os.path.isdir(img_in):
                continue
            logger.info(f"↳ Processing: {ds_name}/{split}")
            for img_fn in os.listdir(img_in):
                if not img_fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                base, ext = os.path.splitext(img_fn)
                new_base = f"{ds_name}_{base}"
                shutil.copy2(
                    os.path.join(img_in, img_fn),
                    os.path.join(TARGET_DIR, split, "images", new_base + ext)
                )
                src_lbl = os.path.join(lbl_in, base + ".txt")
                dst_lbl = os.path.join(TARGET_DIR, split, "labels", new_base + ".txt")
                if os.path.isfile(src_lbl):
                    lines = []
                    for line in open(src_lbl):
                        parts = line.strip().split()
                        if not parts:
                            continue
                        parts[0] = "0"
                        lines.append(" ".join(parts))
                    with open(dst_lbl, "w") as fw:
                        fw.write("\n".join(lines))

    data_cfg = {
        "path": TARGET_DIR,
        "train": f"{SUBSETS[0]}/images",
        "val":   f"{SUBSETS[1]}/images",
        "test":  f"{SUBSETS[2]}/images",
        "nc":    len(ALL_NAMES),
        "names": ALL_NAMES
    }
    with open(os.path.join(TARGET_DIR, "data.yaml"), "w") as f:
        yaml.dump(data_cfg, f, sort_keys=False)
    logger.info(f"✅ data.yaml created: {data_cfg}")

if __name__ == "__main__":
    main()
