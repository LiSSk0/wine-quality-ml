from sklearn import svm  # Import support vector machine classifiers.
from sklearn.cluster import KMeans  # Import KMeans to find representative centres in training inputs.
from sklearn.metrics.pairwise import rbf_kernel  # Import the function that calculates RBF similarities between rows and centres.
import tensorflow as tf  # Import TensorFlow for building and training the FFNN.
from tensorflow.keras import models  # Import Keras model containers, including Sequential.
from tensorflow.keras.layers import Dense  # Import fully connected neural-network layers.
from sklearn_som.som import SOM  # Import the self-organizing map used to learn RBF centres.


# LabML3_FF.py
# input_shape describes one input row: here it contains the number of wine features.
# Nbclasses is the number of output classes: 3 for low, medium, and high.
# learning_rate controls how large the weight updates are during learning.
# 0.001 is our starting learning-rate setting when no value is passed; tuning can replace it.
def create_ffnn(input_shape, Nbclasses, learning_rate=0.001):
    tf.keras.utils.set_random_seed(42)  # Fix random seeds so neural-network initialization and training can be repeated.

    # The hidden-layer sizes below are the fixed initial lab architecture, not values selected by our CV.
    # A neuron computes a weighted combination of its inputs; the activation changes that result before the next layer.
    # sigmoid produces values between 0 and 1; tanh between -1 and 1; linear leaves the value unchanged.
    clf = models.Sequential()  # Create a neural network whose layers run one after another.
    clf.add(Dense(100, activation='sigmoid', input_shape=input_shape))  # Add 100 fully connected neurons with sigmoid activation; specify the input feature shape.
    clf.add(Dense(units=70, activation='sigmoid'))  # Add a hidden layer with 70 neurons and sigmoid activation.
    clf.add(Dense(units=50, activation='tanh'))  # Add a hidden layer with 50 neurons and tanh activation.
    clf.add(Dense(units=60, activation='linear'))  # Add a hidden layer with 60 neurons and a linear activation.
    clf.add(Dense(units=90, activation='tanh'))  # Add a hidden layer with 90 neurons and tanh activation.
    clf.add(Dense(units=40, activation='tanh'))  # Add a hidden layer with 40 neurons and tanh activation.
    clf.add(Dense(Nbclasses, activation='softmax'))  # Output one probability per class; softmax makes the probabilities sum to 1.

    clf.compile(  # Choose how the network will learn and which metric it will report.
        # RMSprop is the rule used to update the network weights after seeing training examples.
        # learning_rate sets the update scale; RMSprop also adjusts updates using past gradients.
        # A smaller rate usually gives slower changes; a larger rate may learn faster but can overshoot.
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),  # Compare integer class labels with softmax probabilities; the outputs are not raw logits.
        metrics=['accuracy'],  # Track the fraction of correctly classified training samples.
    )  # Finish this function call.
    return clf  # Return the classifier to the calling function.


# LabML7_RBF.py
def train_rbf_network(X_train, X_test, y_train, n_centers=None, gamma=0.2, C=1):  # Train an RBF-feature classifier and return it together with predictions for the supplied evaluation inputs.
    if n_centers is None:  # Choose a default centre count if none was supplied.
        # set(y_train) finds the distinct classes; len counts them, giving 3 centres in this project.
        # Using 3 is our initial design choice; the learned centres do not have to correspond one-to-one to classes.
        n_centers = len(set(y_train))
    kmeans = KMeans(n_clusters=n_centers, random_state=42)  # Create KMeans to find the requested number of centres reproducibly.
    kmeans.fit(X_train)  # Find centres using training inputs only.
    centers = kmeans.cluster_centers_  # Read the centre coordinates learned by KMeans.
    # The centres come from training data only; the test set is not used to learn them.
    Ztrain = rbf_kernel(X_train, centers, gamma=gamma)  # For each training row, calculate its similarity to every centre; gamma controls how local similarity is.
    clf = svm.SVC(  # Create an SVM to classify the new RBF similarity features.
        # C is the error-penalty setting for the SVM trained on the RBF features.
        # Larger C pushes harder to avoid training errors; it can also fit noise. Baseline uses 1; tuning tests 1 and 10.
        C=C,
        kernel='linear',  # Use a linear decision function on the already calculated RBF features.
        probability=True,  # Enable probability estimates, although this project uses predicted class labels.
        # tol=0.001 is the numerical tolerance used by the SVM training solver to decide when to stop.
        # Smaller tolerance asks for a more precise solution and can take longer. This fixed setting is not tuned here.
        tol=1e-3,
        random_state=42,  # Fix the random seed for repeatable internal probability estimation.
    )  # Finish this function call.
    clf.fit(Ztrain, y_train)  # Learn to predict classes from the training RBF features.
    Ztest = rbf_kernel(X_test, centers, gamma=gamma)  # Calculate evaluation similarities using the same centres learned from train.
    predictions = clf.predict(Ztest)  # Predict one class for each evaluation row from its RBF features.
    return clf, predictions  # Return both the trained classifier and its predictions.


# LabML8_SOM_RBF.py
def train_som_rbf(X_train, X_test, y_train, map_size=(5, 5), gamma=0.1, C=1):  # Learn SOM centres, build RBF similarities, and classify the supplied evaluation inputs.
    m1, n1 = map_size  # Read the number of rows and columns in the SOM grid.
    dim = X_train.shape[1]  # Count the input features; each SOM centre needs this many coordinates.
    som = SOM(  # Create a self-organizing map to learn representative training-data centres.
        m=m1, n=n1, dim=dim, random_state=42,  # Set SOM grid dimensions, feature count, and a fixed initialization seed.
        # max_iter=50000 caps the total SOM training steps; one step processes one training example.
        # lr=1 is the starting scale for moving a SOM point towards an input; this learning rate decreases during training.
        # sigma=1 sets the neighbourhood width on the SOM grid: nearby grid points also move during learning.
        # These fixed initial SOM settings are not included in our tuning grid.
        max_iter=50000, lr=1, sigma=1,
    )  # Finish this function call.
    som.fit(X_train)  # Learn the SOM centres using training inputs only, without test data.
    centers = som.weights  # Use the learned SOM weight vectors as RBF centres.
    Z = rbf_kernel(X_train, centers, gamma=gamma)  # Convert training inputs into similarities to the SOM centres.
    clf = svm.SVC(  # Create an SVM to classify the new RBF similarity features.
        # C is the error-penalty setting for the SVM trained on the RBF features.
        # Larger C pushes harder to avoid training errors; it can also fit noise. Baseline uses 1; tuning tests 1 and 10.
        C=C,
        kernel='linear',  # Use a linear decision function on the already calculated RBF features.
        probability=True,  # Enable probability estimates, although this project uses predicted class labels.
        # tol=0.001 is the numerical tolerance used by the SVM training solver to decide when to stop.
        # Smaller tolerance asks for a more precise solution and can take longer. This fixed setting is not tuned here.
        tol=1e-3,
        random_state=42,  # Fix the random seed for repeatable internal probability estimation.
    )  # Finish this function call.
    clf.fit(Z, y_train)  # Train the linear SVM on the SOM-based RBF similarities and class labels.
    Z1 = rbf_kernel(X_test, centers, gamma=gamma)  # Convert evaluation inputs using the same training centres and gamma.
    predictions = clf.predict(Z1)  # Predict the evaluation classes from their SOM-based RBF features.
    return som, clf, predictions  # Return the learned SOM, the SVM classifier, and the predictions.
