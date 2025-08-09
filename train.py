import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from ultralytics import YOLO
from config import config

def train():

    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

    model = YOLO(config.get("model.path"))

    if config.get("model.half", False):
        model.model.half()

    model.train(
        data=os.path.join(config.get("dataset.output_path"), "data.yaml"),
        epochs=config.get("train.epochs", 30),
        imgsz=config.get("train.imgsz", 512),
        batch=config.get("train.batch_size", 2),
        patience=config.get("train.patience", 20),
        device=[0],                 
        optimizer=config.get("train.optimizer", "AdamW"),
        lr0=config.get("train.lr0", 0.001),
        lrf=config.get("train.lrf", 0.01),
        augment=config.get("model.augment", True),
        half=config.get("model.half", False),  
       
        mosaic=1.0,
        mixup=0.2,
        copy_paste=0.2,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0005,
        flipud=0.1,
        fliplr=0.5,
        erasing=0.1,
            )
    print("✅ Eğitim tamamlandı!")

if __name__ == "__main__":
    train()
