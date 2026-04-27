import tkinter as tk
from tkinter import filedialog
import sys
import os
from src.predict_and_gradcam import main as predict_and_gradcam_main

def pick_and_run(config_path):
    root = tk.Tk()
    root.withdraw()
    img_path = filedialog.askopenfilename(title='Select a leaf image', filetypes=[('Image Files', '*.jpg;*.jpeg;*.png')])
    if not img_path:
        print('No file selected.')
        sys.exit(0)
    print('Selected:', img_path)
    predict_and_gradcam_main(config_path, img_path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    pick_and_run(args.config)