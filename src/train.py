import argparse
import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from src.utils import load_config, ensure_dir


def build_model(num_classes, img_size, lr):
    base = MobileNetV2(include_top=False, input_shape=(img_size, img_size, 3), weights='imagenet')
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main(config_path):
    cfg = load_config(config_path)
    img_size = cfg.get('image_size', 224)
    batch_size = cfg.get('batch_size', 32)
    epochs = cfg.get('epochs', 10)
    lr = cfg.get('learning_rate', 1e-4)
    train_dir = cfg.get('train_dir', 'data/train')
    val_dir = cfg.get('val_dir', 'data/val')
    model_dir = cfg.get('model_dir', 'models')
    ensure_dir(model_dir)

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

    num_classes = len(train_flow.class_indices)
    model = build_model(num_classes, img_size, lr)

    callbacks = [
        ModelCheckpoint(os.path.join(model_dir, 'best_model.h5'), save_best_only=True, monitor='val_accuracy', mode='max'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    ]

    model.fit(train_flow, validation_data=val_flow, epochs=epochs, callbacks=callbacks)
    model.save(os.path.join(model_dir, 'final_model.h5'))
    print('Training complete. Models saved in', model_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    main(args.config)
