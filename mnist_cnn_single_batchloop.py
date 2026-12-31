import os
import time
import argparse
import numpy as np
import pandas as pd

def flat_to_one_hot(labels, num_classes=10):
    num_labels = labels.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes), dtype=np.float32)
    labels_one_hot.flat[index_offset + labels.ravel()] = 1
    return labels_one_hot

def get_mnist_data(validation_size=2000):
    data = pd.read_csv('Data/train.csv')
    images = data.iloc[:, 1:].values
    labels = data.iloc[:, 0].values.ravel()
    # scale pixels to 0-1, float32 to save memory
    images = images.astype(np.float32) / 255.0
    labels = flat_to_one_hot(labels)
    # first 2000 rows for validation, the rest for training
    validation_images = images[:validation_size]
    validation_labels = labels[:validation_size]
    train_images = images[validation_size:]
    train_labels = labels[validation_size:]
    # reshape to 28x28x1 for the CNN
    train_images = train_images.reshape(train_images.shape[0], 28, 28, 1)
    validation_images = validation_images.reshape(validation_images.shape[0], 28, 28, 1)
    return (train_images, train_labels), (validation_images, validation_labels)

def build_model():
    from keras.models import Sequential
    from keras.layers import (Input, Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D)

    model = Sequential()
    model.add(Input(shape=(28, 28, 1)))
    model.add(Conv2D(32, (5, 5), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Conv2D(64, (5, 5), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Flatten())
    model.add(Dense(1024))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(10))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

WEIGHTS_FILE = 'model.weights.h5'   # Keras 3 needs the .weights.h5 as ending

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    (X_train, y_train), (X_val, y_val) = get_mnist_data()
    model = build_model()
    if os.path.exists(WEIGHTS_FILE):
        model.load_weights(WEIGHTS_FILE)
    # train batch by batch instead of using model.fit
    batch_size = 50
    start = time.perf_counter()
    for epoch in range(args.epochs):
        epoch_start = time.perf_counter()
        # shuffle the data every epoch
        order = np.random.default_rng(epoch).permutation(len(X_train))
        Xs, ys = X_train[order], y_train[order]
        for b in range(0, len(Xs), batch_size):
            model.train_on_batch(Xs[b:b + batch_size], ys[b:b + batch_size])
        epoch_time = time.perf_counter() - epoch_start
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        print(f'Epoch {epoch + 1}: time {epoch_time:.2f}s, val loss {val_loss:.4f}, val accuracy {val_acc:.4f}')
    train_time = time.perf_counter() - start
    score = model.evaluate(X_val, y_val, verbose=0)
    print('Training time (s):', round(train_time, 2))
    print('Validation score:', score[0])
    print('Validation accuracy:', score[1])
    # save the model and weights
    json_string = model.to_json()
    open('model_architecture.json', 'w').write(json_string)
    model.save_weights(WEIGHTS_FILE, overwrite=True)
