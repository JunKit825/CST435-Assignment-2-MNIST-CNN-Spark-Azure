import os
import sys
import time
import types
import argparse
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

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
    images = images.astype(np.float32) / 255.0
    labels = flat_to_one_hot(labels)
    validation_images = images[:validation_size]
    validation_labels = labels[:validation_size]
    train_images = images[validation_size:]
    train_labels = labels[validation_size:]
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

WEIGHTS_FILE = 'model.weights.h5'

# build the model once per worker and reuse it, so we do not rebuild it every sync
def get_worker_model(threads):
    cache = sys.modules.get('_mnist_worker_cache')
    if cache is None:
        if threads > 0:
            import tensorflow as tf
            tf.config.threading.set_intra_op_parallelism_threads(threads)
        cache = types.ModuleType('_mnist_worker_cache')
        cache.model = build_model()
        sys.modules['_mnist_worker_cache'] = cache
    return cache.model

# each worker loads the driver weights, trains K batches and sends the new weights back
def train_partition(partition, weights, epoch, round_idx, sync_steps, batch_size, threads):
    for part_id, X_part, y_part in partition:
        model = get_worker_model(threads)
        model.set_weights(weights)
        order = np.random.default_rng(epoch * 1000 + part_id).permutation(len(X_part))
        start = round_idx * sync_steps * batch_size
        idx = order[start:start + sync_steps * batch_size]
        if len(idx) == 0:
            continue
        t0 = time.perf_counter()
        # train batch by batch instead of using model.fit
        Xs, ys = X_part[idx], y_part[idx]
        for b in range(0, len(idx), batch_size):
            model.train_on_batch(Xs[b:b + batch_size], ys[b:b + batch_size])
        compute_time = time.perf_counter() - t0
        yield model.get_weights(), len(idx), compute_time

# average the weights from all workers, weighted by number of samples
def average_weights(results):
    total = sum(n for _, n, _ in results)
    return [sum(w[i] * (n / total) for w, n, _ in results) for i in range(len(results[0][0]))]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--sync-steps', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--threads', type=int, default=0)
    args = parser.parse_args()

    # master URL comes from spark-submit --master
    spark = SparkSession.builder.appName('mnist-cnn-spark').getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel('WARN')

    (X_train, y_train), (X_val, y_val) = get_mnist_data()
    model = build_model()
    if os.path.exists(WEIGHTS_FILE):
        model.load_weights(WEIGHTS_FILE)

    # split the training data, each worker get 1 part
    shards = np.array_split(np.arange(len(X_train)), args.workers)
    rdd = sc.parallelize([(i, X_train[s], y_train[s]) for i, s in enumerate(shards)], args.workers)
    # keep the data on the workers so it will not sent again every round
    rdd.localCheckpoint()
    rdd.count()

    # calculate the sync rounds needed for 1 epoch
    steps_per_epoch = int(np.ceil(max(len(s) for s in shards) / args.batch_size))
    sync_steps = args.sync_steps if args.sync_steps > 0 else steps_per_epoch
    rounds_per_epoch = int(np.ceil(steps_per_epoch / sync_steps))

    # in each round, broadcast the weights and let the workers done the train, then collect and average the results
    total_compute = 0.0
    total_eval = 0.0
    start = time.perf_counter()
    for epoch in range(args.epochs):
        epoch_start = time.perf_counter()
        for r in range(rounds_per_epoch):
            bw = sc.broadcast(model.get_weights())
            results = rdd.mapPartitions(lambda part, e=epoch, r=r, w=bw: train_partition(part, w.value, e, r, sync_steps, args.batch_size, args.threads)).collect()
            model.set_weights(average_weights(results))
            # slowest worker decide the final compute time
            total_compute += max(c for _, _, c in results)
            bw.destroy()
        epoch_time = time.perf_counter() - epoch_start
        eval_start = time.perf_counter()
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        total_eval += time.perf_counter() - eval_start
        print(f'Epoch {epoch + 1}: time {epoch_time:.2f}s, val loss {val_loss:.4f}, val accuracy {val_acc:.4f}')
    train_time = time.perf_counter() - start

    score = model.evaluate(X_val, y_val, verbose=0)
    print('Workers:', args.workers, '| K (steps per sync):', sync_steps, '| Syncs per epoch:', rounds_per_epoch)
    print('Training time (s):', round(train_time, 2))
    print('Compute time (s):', round(total_compute, 2))
    print('Validation time (s):', round(total_eval, 2))
    print('Overhead: communication + scheduling (s):', round(train_time - total_compute - total_eval, 2))
    print('Validation score:', score[0])
    print('Validation accuracy:', score[1])
    # save the model and weights
    json_string = model.to_json()
    open('model_architecture.json', 'w').write(json_string)
    model.save_weights(WEIGHTS_FILE, overwrite=True)

    spark.stop()
