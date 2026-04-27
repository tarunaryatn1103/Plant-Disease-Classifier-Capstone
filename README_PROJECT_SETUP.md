# Project Setup Notes

1. Put your raw dataset with class subfolders under `data/raw/`.
2. Run preprocessing to create `data/train`, `data/val`, `data/test`.
3. Install requirements and run training.

Example commands:
```powershell
python -m pip install -r requirements.txt
python src/data_preprocessing.py --src data/raw --dst data --img_size 224 --val 0.15 --test 0.15
python src/train.py --config config.yaml
```
