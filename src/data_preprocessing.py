"""Create train/val/test splits and resize images to fixed size.
Usage:
python src/data_preprocessing.py --src data/raw --dst data --img_size 224 --val 0.15 --test 0.15
"""
import argparse
import os
import random
import shutil
from glob import glob
from PIL import Image


def collect_image_paths(src):
    classes = [d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d))]
    mapping = {}
    for cls in classes:
        paths = glob(os.path.join(src, cls, '*'))
        mapping[cls] = [p for p in paths if os.path.isfile(p)]
    return mapping


def split_and_copy(mapping, dst, val_ratio, test_ratio, img_size, seed=42):
    random.seed(seed)
    train_dir = os.path.join(dst, 'train')
    val_dir = os.path.join(dst, 'val')
    test_dir = os.path.join(dst, 'test')
    for p in [train_dir, val_dir, test_dir]:
        os.makedirs(p, exist_ok=True)
    for cls, paths in mapping.items():
        random.shuffle(paths)
        n = len(paths)
        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        n_train = n - n_val - n_test
        splits = {
            'train': paths[:n_train],
            'val': paths[n_train:n_train + n_val],
            'test': paths[n_train + n_val:]
        }
        for split, items in splits.items():
            out_dir = os.path.join(dst, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for src_path in items:
                try:
                    img = Image.open(src_path).convert('RGB')
                    img = img.resize((img_size, img_size))
                    base = os.path.basename(src_path)
                    img.save(os.path.join(out_dir, base))
                except Exception:
                    # skip unreadable images
                    continue


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='raw images folder (class subfolders)')
    parser.add_argument('--dst', default='data', help='destination folder for train/val/test')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--val', type=float, default=0.15)
    parser.add_argument('--test', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    mapping = collect_image_paths(args.src)
    split_and_copy(mapping, args.dst, args.val, args.test, args.img_size, args.seed)
    print('Preprocessing done. Data folders created under', args.dst)
