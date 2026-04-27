import argparse
import numpy as np
import tensorflow as tf
import cv2
import os
from tensorflow.keras.preprocessing import image
from src.utils import load_config


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_and_display_gradcam(img_path, heatmap, cam_path='cam.jpg', alpha=0.4):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed = heatmap * alpha + img
    superimposed = np.uint8(superimposed)
    cv2.imwrite(cam_path, cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))
    print('Grad-CAM saved to', cam_path)


def main(config_path, image_path):
    cfg = load_config(config_path)
    img_size = cfg.get('image_size', 224)
    model_dir = cfg.get('model_dir', 'models')
    model = tf.keras.models.load_model(os.path.join(model_dir, 'best_model.h5'))

    img = image.load_img(image_path, target_size=(img_size, img_size))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0

    # find last conv layer
    last_conv = None
    for layer in reversed(model.layers):
        if len(layer.output_shape) == 4:
            last_conv = layer.name
            break
    if last_conv is None:
        raise ValueError('No convolutional layer found in model')

    heatmap = make_gradcam_heatmap(x, model, last_conv)
    save_and_display_gradcam(image_path, heatmap, cam_path='outputs/gradcam_result.jpg')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--image', required=True, help='path to input image')
    args = parser.parse_args()
    os.makedirs('outputs', exist_ok=True)
    main(args.config, args.image)
