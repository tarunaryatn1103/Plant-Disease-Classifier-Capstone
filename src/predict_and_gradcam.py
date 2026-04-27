import os
import numpy as np
import argparse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from src.utils import load_config
from src.gradcam import make_gradcam_heatmap, save_and_display_gradcam


def main(config_path, image_path):
    cfg = load_config(config_path)
    img_size = cfg.get('image_size', 224)
    train_dir = cfg.get('train_dir', 'data/train')
    model_dir = cfg.get('model_dir', 'models')

    model_path = os.path.join(model_dir, 'best_model.h5')
    model = load_model(model_path)

    labels = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])

    img = image.load_img(image_path, target_size=(img_size, img_size))
    x = image.img_to_array(img)
    x_proc = np.expand_dims(x, axis=0) / 255.0

    preds = model.predict(x_proc)[0]
    idx = int(np.argmax(preds))
    label = labels[idx]
    conf = float(preds[idx])
    print(f'Predicted: {label}  confidence: {conf:.4f}')

    # find last conv layer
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
        for name in ['block_16_project', 'Conv_1', 'conv_pw_13_relu']:
            try:
                _ = model.get_layer(name)
                last_conv = name
                break
            except Exception:
                continue
    if last_conv is None:
        raise ValueError('No convolutional layer found in model')

    heatmap = make_gradcam_heatmap(np.expand_dims(x/255.0, axis=0), model, last_conv, pred_index=idx)
    os.makedirs('outputs/gradcam/single', exist_ok=True)
    outp = os.path.join('outputs/gradcam/single', os.path.basename(image_path).rsplit('.',1)[0] + '_gradcam.jpg')
    save_and_display_gradcam(image_path, heatmap, cam_path=outp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--image', required=True, help='path to input image')
    args = parser.parse_args()
    main(args.config, args.image)
