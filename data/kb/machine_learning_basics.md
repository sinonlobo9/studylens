# Machine Learning Basics

## Supervised learning
In supervised learning a model learns a mapping from inputs to labels using examples. Classification predicts categories, while regression predicts continuous values such as house prices.

## Overfitting and underfitting
A model overfits when it memorizes the training data, including its noise, and performs poorly on new data. The warning sign is a low training error combined with a high validation error. Underfitting is the opposite: the model is too simple to capture the pattern, so both errors stay high.

## Regularization
L2 regularization, also called weight decay or ridge, adds the squared size of the weights to the loss and keeps weights small. L1 regularization, or lasso, adds the absolute size of the weights and can drive some weights exactly to zero, which performs feature selection. Dropout randomly switches off neurons during training so the network cannot rely on any single unit.

## Gradient descent
Gradient descent minimizes the loss by repeatedly moving the parameters a small step in the direction opposite to the gradient. The step size is the learning rate: if it is too large training diverges, and if it is too small training is very slow. Stochastic gradient descent estimates the gradient from a small random mini-batch instead of the whole dataset.

## Evaluation
Data is split into training, validation and test sets. The validation set is used to tune hyperparameters, and the test set is used once at the end to estimate performance on unseen data. For imbalanced classes, precision, recall and the F1 score are more informative than accuracy.

## Convolutional neural networks
A convolutional neural network, or CNN, slides small learned filters across an image to detect local patterns such as edges. Pooling layers downsample the feature maps, which reduces computation and adds some translation invariance. CNNs are the standard architecture for image classification.
