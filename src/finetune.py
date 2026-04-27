import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from src.utils import load_config, ensure_dir


def main(config_path, unfreeze_last=50, epochs=5, lr=1e-5):
    cfg = load_config(config_path)
    img_size = cfg.get('image_size', 224)
    batch_size = cfg.get('batch_size', 32)
    train_dir = cfg.get('train_dir', 'data/train')
    val_dir = cfg.get('val_dir', 'data/val')
    model_dir = cfg.get('model_dir', 'models')
    ensure_dir(model_dir)

    model_path = os.path.join(model_dir, 'best_model.h5')
    model = tf.keras.models.load_model(model_path)

    # Unfreeze last N layers
    total = len(model.layers)
    unfreeze_from = max(0, total - int(unfreeze_last))
    for layer in model.layers[:unfreeze_from]:
        layer.trainable = False
    for layer in model.layers[unfreeze_from:]:
        layer.trainable = True

    # Data generators
    train_gen = ImageDataGenerator(rescale=1./255,
                                   rotation_range=20,
                                   width_shift_range=0.1,
                                   height_shift_range=0.1,
                                   zoom_range=0.1,
                                   horizontal_flip=True)
    val_gen = ImageDataGenerator(rescale=1./255)

    train_flow = train_gen.flow_from_directory(train_dir, target_size=(img_size, img_size), batch_size=batch_size,
                                               class_mode='categorical')
    val_flow = val_gen.flow_from_directory(val_dir, target_size=(img_size, img_size), batch_size=batch_size,
                                           class_mode='categorical')

    # class weights to address imbalance
    y = train_flow.classes
    classes = np.unique(y)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    class_weights = {i: w for i, w in enumerate(class_weights)}

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    callbacks = [
        ModelCheckpoint(os.path.join(model_dir, 'best_finetuned.h5'), save_best_only=True, monitor='val_accuracy', mode='max'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    ]

    model.fit(train_flow, validation_data=val_flow, epochs=epochs, callbacks=callbacks, class_weight=class_weights)
    model.save(os.path.join(model_dir, 'final_finetuned.h5'))
    print('Fine-tuning complete. Saved best_finetuned.h5 and final_finetuned.h5')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--unfreeze', type=int, default=50, help='number of last layers to unfreeze')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-5)
    args = parser.parse_args()
    main(args.config, args.unfreeze, args.epochs, args.lr)
