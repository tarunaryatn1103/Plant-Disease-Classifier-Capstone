import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.utils import load_config


def main(config_path):
    cfg = load_config(config_path)
    img_size = cfg.get('image_size', 224)
    batch_size = cfg.get('batch_size', 32)
    test_dir = cfg.get('test_dir', 'data/test')
    model_dir = cfg.get('model_dir', 'models')

    model_path = os.path.join(model_dir, 'best_model.h5')
    model = load_model(model_path)

    test_gen = ImageDataGenerator(rescale=1./255)
    test_flow = test_gen.flow_from_directory(test_dir, target_size=(img_size, img_size), batch_size=batch_size,
                                             class_mode='categorical', shuffle=False)
    preds = model.predict(test_flow)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_flow.classes
    labels = list(test_flow.class_indices.keys())

    print(classification_report(y_true, y_pred, target_names=labels))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 8))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png')
    print('Confusion matrix saved to outputs/confusion_matrix.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    main(args.config)
