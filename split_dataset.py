import os
import shutil
import random

random.seed(42)

source_dir = "data/raw"
output_dir = "data"

train_ratio = 0.7
val_ratio = 0.15

for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)
    images = os.listdir(class_path)
    random.shuffle(images)

    train_split = int(len(images) * train_ratio)
    val_split = int(len(images) * (train_ratio + val_ratio))

    splits = {
        "train": images[:train_split],
        "val": images[train_split:val_split],
        "test": images[val_split:]
    }

    for split_name, split_images in splits.items():
        split_dir = os.path.join(output_dir, split_name, class_name)
        os.makedirs(split_dir, exist_ok=True)

        for img in split_images:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(split_dir, img))
