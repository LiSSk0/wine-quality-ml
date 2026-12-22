from sklearn import svm  # Import support vector machine classifiers.
from sklearn.cluster import KMeans  # Import KMeans to find representative centres in training inputs.
from sklearn.metrics.pairwise import rbf_kernel  # Import the function that calculates RBF similarities between rows and centres.
import tensorflow as tf  # Import TensorFlow for building and training the FFNN.
from tensorflow.keras import models  # Import Keras model containers, including Sequential.
from tensorflow.keras.layers import Dense  # Import fully connected neural-network layers.
from sklearn_som.som import SOM  # Import the self-organizing map used to learn RBF centres.


# LabML3_FF.py
def create_ffnn(input_shape, Nbclasses, learning_rate=0.001):  # Build and return the lab FFNN; input_shape gives the feature count and Nbclasses the class count.
    tf.keras.utils.set_random_seed(42)  # Fix random seeds so neural-network initialization and training can be repeated.

    clf = models.Sequential()  # Create a neural network whose layers run one after another.
    clf.add(Dense(100, activation='sigmoid', input_shape=input_shape))  # Add 100 fully connected neurons with sigmoid activation; specify the input feature shape.
    clf.add(Dense(units=70, activation='sigmoid'))  # Add a hidden layer with 70 neurons and sigmoid activation.
    clf.add(Dense(units=50, activation='tanh'))  # Add a hidden layer with 50 neurons and tanh activation.
    clf.add(Dense(units=60, activation='linear'))  # Add a hidden layer with 60 neurons and a linear activation.
    clf.add(Dense(units=90, activation='tanh'))  # Add a hidden layer with 90 neurons and tanh activation.
    clf.add(Dense(units=40, activation='tanh'))  # Add a hidden layer with 40 neurons and tanh activation.
    clf.add(Dense(Nbclasses, activation='softmax'))  # Output one probability per class; softmax makes the probabilities sum to 1.

    clf.compile(  # Choose how the network will learn and which metric it will report.
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),  # Use RMSprop to update weights; learning_rate controls the update size.
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),  # Compare integer class labels with softmax probabilities; the outputs are not raw logits.
        metrics=['accuracy'],  # Track the fraction of correctly classified training samples.
    )  # Finish this function call.
    return clf  # Return the classifier to the calling function.


# LabML7_RBF.py
def train_rbf_network(X_train, X_test, y_train, n_centers=None, gamma=0.2, C=1):  # Train an RBF-feature classifier and return it together with predictions for the supplied evaluation inputs.
    if n_centers is None:  # Choose a default centre count if none was supplied.
        n_centers = len(set(y_train))  # Use one centre per distinct training class as the initial setting.
    kmeans = KMeans(n_clusters=n_centers, random_state=42)  # Create KMeans to find the requested number of centres reproducibly.
    kmeans.fit(X_train)  # Find centres using training inputs only.
    centers = kmeans.cluster_centers_  # Read the centre coordinates learned by KMeans.
    # The centres come from training data only; the test set is not used to learn them.
    Ztrain = rbf_kernel(X_train, centers, gamma=gamma)  # For each training row, calculate its similarity to every centre; gamma controls how local similarity is.
    clf = svm.SVC(  # Create an SVM to classify the new RBF similarity features.
        C=C,  # Set the SVM penalty for training errors; a larger C penalizes errors more strongly.
        kernel='linear',  # Use a linear decision function on the already calculated RBF features.
        probability=True,  # Enable probability estimates, although this project uses predicted class labels.
        tol=1e-3,  # Set the optimization stopping tolerance to 0.001.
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
        max_iter=50000, lr=1, sigma=1,  # Set the SOM iteration limit, initial learning rate, and neighbourhood width.
    )  # Finish this function call.
    som.fit(X_train)  # Learn the SOM centres using training inputs only, without test data.
    centers = som.weights  # Use the learned SOM weight vectors as RBF centres.
    Z = rbf_kernel(X_train, centers, gamma=gamma)  # Convert training inputs into similarities to the SOM centres.
    clf = svm.SVC(  # Create an SVM to classify the new RBF similarity features.
        C=C,  # Set the SVM penalty for training errors; a larger C penalizes errors more strongly.
        kernel='linear',  # Use a linear decision function on the already calculated RBF features.
        probability=True,  # Enable probability estimates, although this project uses predicted class labels.
        tol=1e-3,  # Set the optimization stopping tolerance to 0.001.
        random_state=42,  # Fix the random seed for repeatable internal probability estimation.
    )  # Finish this function call.
    clf.fit(Z, y_train)  # Train the linear SVM on the SOM-based RBF similarities and class labels.
    Z1 = rbf_kernel(X_test, centers, gamma=gamma)  # Convert evaluation inputs using the same training centres and gamma.
    predictions = clf.predict(Z1)  # Predict the evaluation classes from their SOM-based RBF features.
    return som, clf, predictions  # Return the learned SOM, the SVM classifier, and the predictions.
