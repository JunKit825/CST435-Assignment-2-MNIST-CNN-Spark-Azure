# MNIST CNN Single Machine and Spark

This project trains a CNN model to recognise handwritten digits (0 to 9) using a single machine version and a Spark version that shares the training between several workers on Azure.

## Folder Structure

```
├── Data/
│   └── train.csv
├── mnist_cnn_single_batchloop.py
├── mnist_cnn_spark_batchloop.py
├── model_architecture.json (exist after running)
└── model.weights.h5 (exist after running)
```

## Files

- `mnist_cnn_single_batchloop.py` — Single machine version. One machine does all the training.
- `mnist_cnn_spark_batchloop.py` — Spark version. Each worker trains on its own part of the data, then the results are averaged into one model.
- `Data/train.csv` — Dataset used by both programs. Each row is one digit image and its correct answer.
- `model_architecture.json` — The structure of the model.
- `model.weights.h5` — The trained weights of the model.

## Requirements

- Python 3
- Java (needed by Spark)
- Apache Spark
- Python packages: numpy, pandas, tensorflow, keras (version 3), pyspark

For the Spark version, the Python packages must be installed on every machine.


## Experiment Reminder

When comparing the single machine and Spark results:

- Use the same `train.csv` for every experiment.
- Use the same number of epochs and the same batch size.
- Delete `model.weights.h5` before every run. If it exists, the program will continue from the old weights instead of starting fresh.
- Only change the number of workers when testing the speedup.

Dataset details:

```
Dataset: train.csv
Total images: 42000
Training images: 40000
Validation images: 2000
Image size: 28 x 28
Batch size: 50
```

## Output

Both programs display the training time, validation score and validation accuracy in the terminal.

The Spark version also displays the compute time and the overhead, which is the extra time spent on communication and scheduling.
