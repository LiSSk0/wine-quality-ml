import numpy as np  # Use NumPy for arrays, unique class labels, averages, and standard deviations.
import tensorflow as tf  # Import TensorFlow for building and training the FFNN.
from sklearn.base import clone  # Import clone to make a fresh untrained classifier for each CV fold.
from sklearn.metrics import f1_score  # Import F1 scoring; macro averaging gives equal weight to all classes.
from sklearn.model_selection import ParameterGrid, StratifiedKFold  # Import all-combination parameter search and folds with similar class proportions.
from sklearn.pipeline import Pipeline  # Import a pipeline to keep preprocessing and classification together.
from sklearn.preprocessing import StandardScaler  # Import the scaler that uses training means and standard deviations.

from models import create_ffnn, train_rbf_network, train_som_rbf  # Import the custom neural-network training functions from models.py.


def tune_classifier(name, classifier, parameters, X_train, y_train, scale=True):  # Try settings for a library classifier using five-fold CV; optionally scale inputs inside each fold.
    # the same five folds are used for every combination and every classifier
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # Make five repeatable folds with similar class proportions; each fold is validation once.
    best_score = -1  # Start below every possible F1-score so the first tested combination can become best.
    best_params = None  # No winning settings have been selected yet.

    for params in ParameterGrid(parameters):  # Try every combination of the parameter values listed in the grid.
        scores = []  # Start an empty list for the five validation macro-F1 scores of this combination.
        for train_index, validation_index in cv.split(X_train, y_train):  # Get row positions for four training folds and one validation fold within the training set.
            X_train_fold = X_train.iloc[train_index]  # Take the input rows used for training in this fold.
            X_validation = X_train.iloc[validation_index]  # Take the input rows held out for validation in this fold.
            y_train_fold = y_train.iloc[train_index]  # Take the true classes matching the training rows of this fold.
            y_validation = y_train.iloc[validation_index]  # Take the true classes matching the validation rows of this fold.

            # a fresh model for each fold. scaling is fitted on that fold only
            model = clone(classifier).set_params(**params)  # Create a fresh, untrained copy and apply this combination; **params passes named settings.
            if scale:  # Add scaling when this classifier needs it.
                model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
                    ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
                    ('classifier', model),  # Place the current classifier after the scaler in the pipeline.
                ])  # Finish the list of pipeline steps and create the pipeline.
            model.fit(X_train_fold, y_train_fold)  # Fit on these four folds only; a pipeline also fits its scaler on these rows only.
            predictions = model.predict(X_validation)  # Predict classes for the held-out validation fold.
            scores.append(f1_score(  # Calculate and store macro-F1 for this validation fold.
                y_validation, predictions, average='macro', zero_division=0,  # Compare validation labels and predictions; average class F1-scores equally and use 0 if undefined.
            ))  # Finish the metric calculation and add its result to the score list.

        score = np.mean(scores)  # Average the five fold scores to judge this parameter combination.
        std = np.std(scores)  # Measure how much the scores differ between folds; smaller means more consistent.
        print(f'{name}: {params}, CV macro-F1={score:.4f}, std={std:.4f}')  # Show the settings, mean CV score, and variation between folds.
        if score > best_score:  # Keep this combination if its mean validation macro-F1 is higher than the best so far.
            best_score = score  # Remember the new best mean validation score.
            best_params = params  # Remember the parameter combination that produced this score.

    # train the best configuration on all training data
    best_model = clone(classifier).set_params(**best_params)  # Create a fresh classifier with the selected settings for the final training fit.
    if scale:  # Add scaling when this classifier needs it.
        best_model = Pipeline(steps=[  # Combine a fresh scaler with the winning classifier for final training and test predictions.
            ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
            ('classifier', best_model),  # Put the winning classifier after the scaler.
        ])  # Finish the list of pipeline steps and create the pipeline.
    best_model.fit(X_train, y_train)  # Fit the winning configuration on all training rows; keep the test set unused here.
    print(f'BEST {name}: {best_params}, CV macro-F1={best_score:.4f}')  # Print the winning settings and their mean validation score.
    return best_model, best_params, best_score  # Return the model fitted on all train, its settings, and the CV score.


def tune_ffnn(X_train, y_train):  # Select the FFNN learning rate and epoch count using training-data cross-validation.
    # learning_rate controls weight-update size; test the starting value 0.001 and the larger value 0.005.
    # epochs is the number of full passes through training rows; test 100 and 200 passes.
    # These are manually listed candidates: 2 rates x 2 epoch counts = 4 combinations.
    # Five-fold CV chooses the highest mean macro-F1 among these four; 500 baseline epochs are not in this grid.
    parameters = {'learning_rate': [0.001, 0.005], 'epochs': [100, 200]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # Make five repeatable folds with similar class proportions; each fold is validation once.
    best_score = -1  # Start below every possible F1-score so the first tested combination can become best.
    best_params = None  # No winning settings have been selected yet.

    for params in ParameterGrid(parameters):  # Try every combination of the parameter values listed in the grid.
        scores = []  # Start an empty list for the five validation macro-F1 scores of this combination.
        for train_index, validation_index in cv.split(X_train, y_train):  # Get row positions for four training folds and one validation fold within the training set.
            X_train_fold = X_train.iloc[train_index]  # Take the input rows used for training in this fold.
            X_validation = X_train.iloc[validation_index]  # Take the input rows held out for validation in this fold.
            y_train_fold = y_train.iloc[train_index]  # Take the true classes matching the training rows of this fold.
            y_validation = y_train.iloc[validation_index]  # Take the true classes matching the validation rows of this fold.

            scaler = StandardScaler()  # Create a scaler that will learn a mean and standard deviation for each input.
            X_train_scaled = scaler.fit_transform(X_train_fold)  # Learn scaling from the four training folds and scale those rows.
            X_validation_scaled = scaler.transform(X_validation)  # Scale validation rows using only the values learned from the training folds.
            tf.keras.backend.clear_session()  # Clear the previous Keras model state before building another network.
            model = create_ffnn(  # Build a fresh FFNN for this parameter combination and fold.
                [X_train_scaled.shape[1]], len(np.unique(y_train_fold)),  # Set the input feature count and the number of classes in the fold training labels.
                # Read the weight-update size from the current parameter combination.
                learning_rate=params['learning_rate'],
            )  # Finish this function call.
            # Repeat the fold training data 100 or 200 times, according to the current candidate.
            # Each full pass is one epoch; verbose=0 hides the progress messages.
            model.fit(X_train_scaled, y_train_fold, epochs=params['epochs'], verbose=0)
            predictions = model.predict(X_validation_scaled, verbose=0).argmax(axis=1)  # Choose the most probable class for each validation row.

            scores.append(f1_score(  # Calculate and store macro-F1 for this validation fold.
                y_validation, predictions, average='macro', zero_division=0,  # Compare validation labels and predictions; average class F1-scores equally and use 0 if undefined.
            ))  # Finish the metric calculation and add its result to the score list.

        score = np.mean(scores)  # Average the five fold scores to judge this parameter combination.
        std = np.std(scores)  # Measure how much the scores differ between folds; smaller means more consistent.
        print(f'FFNN: {params}, CV macro-F1={score:.4f}, std={std:.4f}')  # Print the tested FFNN settings, mean validation score, and fold-to-fold variation.
        if score > best_score:  # Keep this combination if its mean validation macro-F1 is higher than the best so far.
            best_score = score  # Remember the new best mean validation score.
            best_params = params  # Remember the parameter combination that produced this score.

    print(f'BEST FFNN: {best_params}, CV macro-F1={best_score:.4f}')  # Print the FFNN settings with the highest mean validation macro-F1.
    return best_params, best_score  # Return the chosen settings and CV score; final training happens in preprocessing.


def tune_rbf_network(X_train, y_train):  # Choose RBF centre count, gamma, and SVM C using five-fold CV on training data.
    # n_centers is the number of learned reference points used to describe each wine by similarities.
    # Compare the initial 3 centres with larger representations using 10 or 25 centres.
    # gamma controls how quickly similarity falls with distance; 0.2 is more local than 0.1.
    # C controls the SVM penalty for training mistakes; 10 penalizes them more than 1.
    # These are manually chosen candidates; CV compares 12 combinations and selects by mean macro-F1.
    parameters = {'n_centers': [3, 10, 25], 'gamma': [0.1, 0.2], 'C': [1, 10]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # Make five repeatable folds with similar class proportions; each fold is validation once.
    best_score = -1  # Start below every possible F1-score so the first tested combination can become best.
    best_params = None  # No winning settings have been selected yet.

    for params in ParameterGrid(parameters):  # Try every combination of the parameter values listed in the grid.
        scores = []  # Start an empty list for the five validation macro-F1 scores of this combination.
        for train_index, validation_index in cv.split(X_train, y_train):  # Get row positions for four training folds and one validation fold within the training set.
            X_train_fold = X_train.iloc[train_index]  # Take the input rows used for training in this fold.
            X_validation = X_train.iloc[validation_index]  # Take the input rows held out for validation in this fold.
            y_train_fold = y_train.iloc[train_index]  # Take the true classes matching the training rows of this fold.
            y_validation = y_train.iloc[validation_index]  # Take the true classes matching the validation rows of this fold.

            scaler = StandardScaler()  # Create a scaler that will learn a mean and standard deviation for each input.
            X_train_scaled = scaler.fit_transform(X_train_fold)  # Learn scaling from the four training folds and scale those rows.
            X_validation_scaled = scaler.transform(X_validation)  # Scale validation rows using only the values learned from the training folds.
            _, predictions = train_rbf_network(  # Train a fresh model on these training folds and get predictions for the validation fold.
                X_train_scaled, X_validation_scaled, y_train_fold,  # Train on scaled fold-training inputs and predict scaled validation inputs.
                n_centers=params['n_centers'], gamma=params['gamma'], C=params['C'],  # Use the selected centre count, RBF gamma, and SVM C.
            )  # Finish this function call.

            scores.append(f1_score(  # Calculate and store macro-F1 for this validation fold.
                y_validation, predictions, average='macro', zero_division=0,  # Compare validation labels and predictions; average class F1-scores equally and use 0 if undefined.
            ))  # Finish the metric calculation and add its result to the score list.

        score = np.mean(scores)  # Average the five fold scores to judge this parameter combination.
        std = np.std(scores)  # Measure how much the scores differ between folds; smaller means more consistent.
        print(f'RBF network: {params}, CV macro-F1={score:.4f}, std={std:.4f}')  # Print the tested RBF settings, mean CV score, and variation between folds.
        if score > best_score:  # Keep this combination if its mean validation macro-F1 is higher than the best so far.
            best_score = score  # Remember the new best mean validation score.
            best_params = params  # Remember the parameter combination that produced this score.

    print(f'BEST RBF network: {best_params}, CV macro-F1={best_score:.4f}')  # Print the RBF settings with the highest mean validation macro-F1.
    return best_params, best_score  # Return the chosen settings and CV score; final training happens in preprocessing.


def tune_som_rbf(X_train, y_train):  # Choose SOM grid size, RBF gamma, and SVM C using training-data CV.
    # map_size is the SOM grid shape: (3, 3) learns 9 reference points; (5, 5) learns 25.
    # gamma controls the width of RBF influence: the larger 0.2 value makes it narrower than 0.1.
    # C controls the SVM training-error penalty; compare 1 with the stronger penalty 10.
    # CV compares all 8 manually listed combinations; no candidate is assumed to be best in advance.
    parameters = {'map_size': [(3, 3), (5, 5)], 'gamma': [0.1, 0.2], 'C': [1, 10]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # Make five repeatable folds with similar class proportions; each fold is validation once.
    best_score = -1  # Start below every possible F1-score so the first tested combination can become best.
    best_params = None  # No winning settings have been selected yet.

    for params in ParameterGrid(parameters):  # Try every combination of the parameter values listed in the grid.
        scores = []  # Start an empty list for the five validation macro-F1 scores of this combination.
        for train_index, validation_index in cv.split(X_train, y_train):  # Get row positions for four training folds and one validation fold within the training set.
            X_train_fold = X_train.iloc[train_index]  # Take the input rows used for training in this fold.
            X_validation = X_train.iloc[validation_index]  # Take the input rows held out for validation in this fold.
            y_train_fold = y_train.iloc[train_index]  # Take the true classes matching the training rows of this fold.
            y_validation = y_train.iloc[validation_index]  # Take the true classes matching the validation rows of this fold.

            scaler = StandardScaler()  # Create a scaler that will learn a mean and standard deviation for each input.
            X_train_scaled = scaler.fit_transform(X_train_fold)  # Learn scaling from the four training folds and scale those rows.
            X_validation_scaled = scaler.transform(X_validation)  # Scale validation rows using only the values learned from the training folds.
            _, _, predictions = train_som_rbf(  # Train a fresh model on these training folds and get predictions for the validation fold.
                X_train_scaled, X_validation_scaled, y_train_fold,  # Train on scaled fold-training inputs and predict scaled validation inputs.
                map_size=params['map_size'], gamma=params['gamma'], C=params['C'],  # Use the selected SOM grid size, RBF gamma, and SVM C.
            )  # Finish this function call.

            scores.append(f1_score(  # Calculate and store macro-F1 for this validation fold.
                y_validation, predictions, average='macro', zero_division=0,  # Compare validation labels and predictions; average class F1-scores equally and use 0 if undefined.
            ))  # Finish the metric calculation and add its result to the score list.

        score = np.mean(scores)  # Average the five fold scores to judge this parameter combination.
        std = np.std(scores)  # Measure how much the scores differ between folds; smaller means more consistent.
        print(f'SOM + RBF: {params}, CV macro-F1={score:.4f}, std={std:.4f}')  # Print the tested SOM + RBF settings, mean CV score, and fold variation.
        if score > best_score:  # Keep this combination if its mean validation macro-F1 is higher than the best so far.
            best_score = score  # Remember the new best mean validation score.
            best_params = params  # Remember the parameter combination that produced this score.

    print(f'BEST SOM + RBF: {best_params}, CV macro-F1={best_score:.4f}')  # Print the SOM + RBF settings with the highest mean validation macro-F1.
    return best_params, best_score  # Return the chosen settings and CV score; final training happens in preprocessing.
