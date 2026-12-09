# Part B, Stage 3: Neural network challenger (PyTorch)

- Same features, same splits and same seed (42) as Stages 1 and 2, so the comparison is fair
- Network: input -> 64 -> 32 -> 1 (ReLU, dropout 0.1), Adam, early stopping on a validation slice of the training data
- The pipeline is the preprocessing step plus the network weights; its total size must stay under 25 MB

## Task 1: Delivery time. Neural network trained for 34 epochs (early stopping)
| model                         |   test_MAE_min |   test_RMSE_min |   test_R2 |
|:------------------------------|---------------:|----------------:|----------:|
| Linear Regression (reference) |          3.486 |           4.739 |     0.884 |
| Neural Network (PyTorch)      |          3.577 |           4.808 |     0.881 |
- Pipeline size (weights + preprocessing): 0.019 MB (limit is 25 MB)

## Task 2: Cancellation risk. Neural network trained for 17 epochs, positive class weight 14.3
- A random guess scores PR-AUC = 0.065. Threshold 0.790 was tuned on the validation slice of the training data, not on the test set.
| model                           |   test_PR_AUC |   test_ROC_AUC |   precision |   recall |      F1 |
|:--------------------------------|--------------:|---------------:|------------:|---------:|--------:|
| Logistic Regression (reference) |         0.319 |          0.786 |     nan     |  nan     | nan     |
| Neural Network (PyTorch)        |         0.281 |          0.776 |       0.374 |    0.255 |   0.303 |
- Pipeline size (weights + preprocessing): 0.019 MB (limit is 25 MB)