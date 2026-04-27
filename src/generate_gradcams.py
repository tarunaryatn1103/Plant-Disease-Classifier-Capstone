import os
import numpy as np
from src.utils import load_config
import tensorflow as tf

from src.gradcam import make_gradcam_heatmap, save_and_display_gradcam


def main(config_path, n_mis=5, n_corr=5):
    cfg = load_config(config_path)
    img_size = cfg.get('image_size', 224)
    batch_size = cfg.get('batch_size', 32)
    test_dir = cfg.get('test_dir', 'data/test')
    model_dir = cfg.get('model_dir', 'models')

    model = tf.keras.models.load_model(os.path.join(model_dir, 'best_model.h5'))

    test_gen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    test_flow = test_gen.flow_from_directory(test_dir, target_size=(img_size, img_size),
                                             batch_size=batch_size, class_mode='categorical', shuffle=False)

    preds = model.predict(test_flow)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_flow.classes
    filepaths = test_flow.filepaths

    mis_idx = np.where(y_pred != y_true)[0]
    corr_idx = np.where(y_pred == y_true)[0]

    os.makedirs('outputs/gradcam/misclassified', exist_ok=True)
    os.makedirs('outputs/gradcam/correct', exist_ok=True)

    # select samples
    np.random.seed(42)
    sel_mis = np.random.choice(mis_idx, size=min(n_mis, len(mis_idx)), replace=False) if len(mis_idx)>0 else []
    sel_corr = np.random.choice(corr_idx, size=min(n_corr, len(corr_idx)), replace=False) if len(corr_idx)>0 else []

    # find last conv layer name (robust)
    last_conv = None
    for layer in reversed(model.layers):
        out_shape = getattr(layer, 'output_shape', None)
        name = getattr(layer, 'name', '')
        if out_shape and isinstance(out_shape, (list, tuple)) and len(out_shape) >= 4:
            last_conv = layer.name
            break
        if 'conv' in name.lower() or 'block_' in name.lower():
            last_conv = layer.name
            break
    if last_conv is None:
        # fallback common MobileNet layer names
        for name in ['block_16_project', 'Conv_1', 'conv_pw_13_relu']:
            try:
                _ = model.get_layer(name)
                last_conv = name
                break
            except Exception:
                continue
    if last_conv is None:
        raise ValueError('No convolutional layer found in model')

    for i, idx in enumerate(sel_mis):
        img_path = filepaths[idx]
        x = tf.keras.preprocessing.image.load_img(img_path, target_size=(img_size, img_size))
        x_arr = tf.keras.preprocessing.image.img_to_array(x)
        x_arr = np.expand_dims(x_arr, axis=0) / 255.0
        heatmap = make_gradcam_heatmap(x_arr, model, last_conv)
        outp = f'outputs/gradcam/misclassified/mis_{i}_idx{idx}.jpg'
        save_and_display_gradcam(img_path, heatmap, cam_path=outp)

    for i, idx in enumerate(sel_corr):
        img_path = filepaths[idx]
        x = tf.keras.preprocessing.image.load_img(img_path, target_size=(img_size, img_size))
        x_arr = tf.keras.preprocessing.image.img_to_array(x)
        x_arr = np.expand_dims(x_arr, axis=0) / 255.0
        heatmap = make_gradcam_heatmap(x_arr, model, last_conv)
        outp = f'outputs/gradcam/correct/corr_{i}_idx{idx}.jpg'
        save_and_display_gradcam(img_path, heatmap, cam_path=outp)

    print('Saved Grad-CAMs to outputs/gradcam/')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--n_mis', type=int, default=5)
    parser.add_argument('--n_corr', type=int, default=5)
    args = parser.parse_args()
    main(args.config, args.n_mis, args.n_corr)
