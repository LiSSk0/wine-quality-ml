import numpy as np  # Use NumPy for arrays, unique class labels, averages, and standard deviations.
import pandas as pd  # Use pandas tables to read, clean, display, and save data.
from sklearn import svm, tree  # Import support vector machines and decision trees.
from sklearn.dummy import DummyClassifier  # Import a simple reference classifier that can always predict the most frequent class.
from sklearn.ensemble import RandomForestClassifier  # Import the random forest classifier, which combines multiple trees.
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier  # Import the three linear classifier types used in this project.
from sklearn.metrics import classification_report  # Import the function that calculates class precision, recall, F1-score, and support.
from sklearn.model_selection import train_test_split  # Import the function that splits inputs and labels into training and test sets.
from sklearn.neighbors import KNeighborsClassifier  # Import KNN, which predicts using nearby training examples.
from sklearn.neural_network import MLPClassifier  # Import the scikit-learn multilayer neural network classifier.
from sklearn.pipeline import Pipeline  # Import a pipeline to keep preprocessing and classification together.
from sklearn.preprocessing import StandardScaler  # Import the scaler that uses training means and standard deviations.

from models import create_ffnn, train_rbf_network, train_som_rbf  # Import the custom neural-network training functions from models.py.
from plots import plot_confusion_matrix  # Import the function that draws and saves confusion matrices.
from tuning import tune_classifier, tune_ffnn, tune_rbf_network, tune_som_rbf  # Import the parameter-search functions from tuning.py.


SHOW_PLOTS = False  # Save matrix images without opening plot windows.


def record_result(name, version, y_test, predictions, results, reports, parameters=None, cv_score=None):  # Evaluate one model; add metrics to the shared lists and save its confusion matrix.
    # makes report
    report = classification_report(  # Calculate precision, recall, F1-score, support, and overall results.
        y_test, predictions, labels=[0, 1, 2],  # Compare true test classes with predictions, in class order 0, 1, 2.
        target_names=['low', 'medium', 'high'], output_dict=True, zero_division=0,  # Use readable class names, return a dictionary, and use 0 for undefined metrics.
    )  # Finish this function call.
    accuracy = report.pop('accuracy')  # Take overall accuracy out of the report and keep it for the comparison table.
    report.pop('weighted avg')  # Remove weighted averages so they appear in neither the printed table nor the saved report.
    macro_f1 = report['macro avg']['f1-score']  # Get the mean F1-score of the three classes, giving each class equal weight.

    print(f'\n{name} ({version})')  # Print the model name and whether this is baseline or tuned.
    print(f'Accuracy: {accuracy:.4f}')  # Print overall test accuracy with four decimal places.
    print(f'Macro-F1: {macro_f1:.4f}')  # Print test macro-F1 with four decimal places.
    print(pd.DataFrame(report).T.round(4).to_string())  # Make classes the table rows and print their metrics rounded to four decimals.

    for label, values in report.items():  # Read each class or macro-average row and its metric values.
        reports.append({'model': name, 'version': version, 'class': label, **values})  # Add one report row; **values inserts precision, recall, F1-score, and support.
    results.append({  # Add one summary row to the results list; the CSV is written later.
        'model': name, 'version': version, 'accuracy': accuracy,  # Store the model name, baseline/tuned version, and test accuracy.
        'macro_f1': macro_f1, 'parameters': str(parameters), 'cv_macro_f1': cv_score,  # Store test macro-F1, parameter settings as text, and the tuning CV score.
    })  # Finish this summary row and add it to the results list.
    filename = name.lower().replace(' ', '_').replace('+', 'plus')  # Make a simple filename from the model name.
    plot_confusion_matrix(  # Create and save an image showing correct predictions and mistakes.
        y_test, predictions, title=f'{name} ({version})',  # Use true and predicted classes and put the model name in the image title.
        output_path=f'results/plots/{version}/{filename}.png', show=SHOW_PLOTS,  # Save in the baseline or tuned folder; SHOW_PLOTS controls whether a window opens.
    )  # Finish this function call.


def preprocessing(df: pd.DataFrame):  # Prepare the data, run every baseline and tuned model, and save the comparison.
    X = df.drop(columns='quality')  # Use the 11 measurement columns as inputs; remove the answer column.
    y = df['quality'].map({'low': 0, 'medium': 1, 'high': 2})  # Encode the target classes as 0 = low, 1 = medium, and 2 = high.
    X_train, X_test, y_train, y_test = train_test_split(  # Split inputs and answers together into training and test sets.
        X, y, test_size=0.33, random_state=42, stratify=y,  # Keep 33% for test; seed 42 repeats the split; stratify keeps similar class proportions.
        # random_state means that the same rows will be assigned to the training and test sets each time we run the code
        # stratify means that if there are 20% of samples are high, then Train and Test will have around 20% of high too
    )  # Finish this function call.
    results = []  # Start an empty list for one summary row per model and version.
    reports = []  # Start an empty list for the detailed class-report rows.

    print()  # Print a blank line to separate console sections.
    print('Models with default parameters')  # Mark the start of the library-model baseline section.

    # Logistic Regression
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', LogisticRegression(random_state=42)),  # Create logistic regression; set the seed and use defaults for the other parameters.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Logistic Regression', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Perceptron
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', Perceptron(random_state=42)),  # Create a Perceptron with a fixed seed and otherwise default settings.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Perceptron', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # MLP
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', MLPClassifier(random_state=42)),  # Create the library neural network with a fixed seed and otherwise default settings.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('MLP', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Linear SGD
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', SGDClassifier(random_state=42)),  # Create a linear classifier trained with stochastic gradient descent.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Linear SGD', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Linear SVM
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', svm.SVC(kernel='linear', random_state=42)),  # Use a linear SVM; the linear kernel is chosen explicitly.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Linear SVM', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # RBF SVM
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', svm.SVC(random_state=42)),  # Create an SVM using its default RBF kernel.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('RBF SVM', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # KNN
    model = Pipeline(steps=[  # Combine scaling and the classifier so training and prediction use the same steps.
        ('scaler', StandardScaler()),  # Scale each input using its training mean and standard deviation.
        ('classifier', KNeighborsClassifier()),  # Create KNN with its default 5 neighbours; KNN has no random_state parameter.
    ])  # Finish the list of pipeline steps and create the pipeline.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('KNN', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Decision Tree
    model = tree.DecisionTreeClassifier(random_state=42)  # Create the baseline decision tree; trees do not need feature scaling.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Decision Tree', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Random Forest
    model = RandomForestClassifier(random_state=42)  # Create the baseline random forest with a fixed seed.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Random Forest', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Dummy
    # just shows the accuracy of always predicting the most frequent class (for us its low)
    model = DummyClassifier(strategy='most_frequent', random_state=42)  # Always predict the most frequent training class (low) as a simple reference.
    model.fit(X_train, y_train)  # Learn from training inputs and their true classes; fit scaling here if using a pipeline.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Dummy', 'baseline', y_test, predictions, results, reports)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    print()  # Print a blank line to separate console sections.
    print('Models with configurations from labs')  # Mark the start of the custom models using initial lab settings.
    scaler = StandardScaler()  # Create a scaler that will learn a mean and standard deviation for each input.
    X_train_scaled = scaler.fit_transform(X_train)  # Learn scaling from train only, then scale the training inputs.
    X_test_scaled = scaler.transform(X_test)  # Scale test inputs using the means and standard deviations learned from train.

    # FFNN
    model = create_ffnn([X_train_scaled.shape[1]], len(np.unique(y_train)))  # Build an FFNN with one input per feature and one output per class.
    # One epoch is one full pass through the training data, usually in smaller batches.
    # 500 means repeat this 500 times. This is the initial baseline choice, not a proven best number.
    # More epochs take longer and may cause overfitting. verbose=0 hides training progress.
    model.fit(X_train_scaled, y_train, epochs=500, verbose=0)
    predictions = model.predict(X_test_scaled, verbose=0).argmax(axis=1)  # Get class probabilities and choose the class with the highest probability for each test row.
    record_result('FFNN', 'baseline', y_test, predictions, results, reports,  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.
                  # epochs=500 means 500 full passes through all training rows; weights are updated during each pass.
                  # learning_rate=0.001 controls the size of weight updates. It is not an accuracy target or a fixed 0.1% change.
                  # These are initial baseline settings, not settings selected as best by cross-validation.
                  # This line only records the settings in the results; fit() and create_ffnn() above actually use them.
                  parameters={'epochs': 500, 'learning_rate': 0.001})

    # RBF network: centers are selected using training data only
    _, predictions = train_rbf_network(X_train_scaled, X_test_scaled, y_train)  # Train the RBF network and get test predictions; _ ignores the returned classifier.
    record_result('RBF network', 'baseline', y_test, predictions, results, reports,  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.
                  # n_centers=3 means represent the training data using 3 learned reference points.
                  # gamma=0.2 controls how fast similarity decreases with distance; larger gamma means a narrower influence.
                  # C=1 sets the SVM penalty for training errors; a larger C pushes harder to avoid those errors.
                  # These are initial baseline settings recorded here, not settings chosen by CV.
                  parameters={'n_centers': 3, 'gamma': 0.2, 'C': 1})

    # SOM + RBF
    _, _, predictions = train_som_rbf(X_train_scaled, X_test_scaled, y_train)  # Train SOM + RBF and get test predictions; ignore the returned SOM and classifier.
    record_result('SOM + RBF', 'baseline', y_test, predictions, results, reports,  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.
                  # map_size=(5, 5) means a SOM grid with 5 rows and 5 columns: 25 learned reference points.
                  # gamma=0.1 controls how fast similarity to each point decreases with distance.
                  # C=1 is the SVM error-penalty setting; larger C gives training mistakes more weight.
                  # These are initial baseline settings; this line only records them in the results.
                  parameters={'map_size': (5, 5), 'gamma': 0.1, 'C': 1})

    # tune on train first. evaluate on test only after the best parameters are chosen
    print()  # Print a blank line to separate console sections.
    print('Tuning: five-fold CV on train, selection by macro-F1')  # Mark tuning; choose settings using training-data cross-validation, not the test set.

    # Logistic Regression
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Logistic Regression', LogisticRegression(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # C controls the strength of the penalty on large model weights: smaller C means stronger regularization.
        # For SVM, larger C also means training errors are penalized more strongly.
        # Try 0.1, 1, and 10 to compare stronger, standard, and weaker regularization.
        # class_weight=None treats samples equally; balanced gives samples from rarer classes more weight.
        # These are candidate settings, not already optimal values; CV chooses among their 6 combinations.
        {'C': [0.1, 1, 10], 'class_weight': [None, 'balanced']},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Logistic Regression', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Perceptron
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Perceptron', Perceptron(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # eta0 is the Perceptron learning rate: it controls how much weights change when correcting mistakes.
        # Try small, medium, and larger update scales: 0.01, 0.1, and 1.
        # penalty=None adds no weight penalty; l2 discourages large weights to help limit overfitting.
        # CV compares all 6 combinations; these numbers are candidates rather than proven best values.
        {'eta0': [0.01, 0.1, 1], 'penalty': [None, 'l2']},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Perceptron', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # MLP
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'MLP', MLPClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # hidden_layer_sizes=(30,) means one hidden layer with 30 neurons; also try 50 and 100 neurons.
        # Neurons learn useful patterns; more neurons increase model capacity and training work.
        # alpha controls the L2 penalty on large weights; 0.01 is stronger than 0.0001.
        # max_iter=1000 allows up to 1000 training iterations, giving more time than the baseline limit of 200.
        # This is a limit, not a guarantee of convergence; training can stop earlier. CV compares the 6 combinations.
        {'hidden_layer_sizes': [(30,), (50,), (100,)], 'alpha': [0.0001, 0.01], 'max_iter': [1000]},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('MLP', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Linear SGD
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Linear SGD', SGDClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # loss defines how a wrong prediction is penalized during training.
        # hinge trains an SVM-style linear classifier; log_loss trains a logistic-regression-style classifier.
        # alpha controls the weight penalty; larger alpha discourages large weights more strongly.
        # Try 3 penalty strengths with both loss choices; CV compares all 6 combinations.
        {'loss': ['hinge', 'log_loss'], 'alpha': [0.0001, 0.001, 0.01]},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Linear SGD', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Linear SVM
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Linear SVM', svm.SVC(kernel='linear', random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # C controls the strength of the penalty on large model weights: smaller C means stronger regularization.
        # For SVM, larger C also means training errors are penalized more strongly.
        # Try 0.1, 1, and 10 to compare stronger, standard, and weaker regularization.
        # class_weight=None treats samples equally; balanced gives samples from rarer classes more weight.
        # These are candidate settings, not already optimal values; CV chooses among their 6 combinations.
        {'C': [0.1, 1, 10], 'class_weight': [None, 'balanced']},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Linear SVM', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # RBF SVM
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'RBF SVM', svm.SVC(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # C is the SVM training-error penalty: larger C pushes harder to avoid training mistakes.
        # gamma controls how quickly RBF similarity falls with distance; larger gamma means more local influence.
        # scale calculates gamma from the input feature count and variance; 0.01 and 0.1 are explicit alternatives.
        # class_weight=None treats samples equally; balanced gives rarer classes more weight.
        # These manually listed candidates make 18 combinations; CV selects the best mean validation macro-F1.
        {'C': [0.1, 1, 10], 'gamma': ['scale', 0.01, 0.1], 'class_weight': [None, 'balanced']},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('RBF SVM', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # KNN
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'KNN', KNeighborsClassifier(),  # Pass the model name and an untrained starting classifier to the parameter search.
        # n_neighbors is how many nearby training wines vote on a new wine: try 3, 5, 10, and 15.
        # Fewer neighbours can follow small local patterns; more neighbours give a smoother vote.
        # uniform gives every neighbour one equal vote; distance gives closer neighbours more influence.
        # CV compares these 8 combinations; it decides which works best on validation folds.
        {'n_neighbors': [3, 5, 10, 15], 'weights': ['uniform', 'distance']},
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('KNN', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Decision Tree
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Decision Tree', tree.DecisionTreeClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # criterion chooses how to judge a split: gini and entropy both favour purer class groups.
        # max_depth limits the number of tree split levels; None means no explicit depth limit, while 4 and 8 limit growth.
        # min_samples_leaf is the smallest allowed number of training wines in an end node: try 1 or 5.
        # Shallower trees and larger leaves can reduce overfitting. CV compares all 12 candidate combinations.
        {'criterion': ['gini', 'entropy'], 'max_depth': [None, 4, 8], 'min_samples_leaf': [1, 5]},
        X_train, y_train, scale=False,  # Use training data only and skip scaling because tree models do not require it.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Decision Tree', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Random Forest
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Random Forest', RandomForestClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        # n_estimators is the number of trees voting in the forest: compare 100 and 200 trees.
        # More trees require more training work; they do not guarantee a better test result.
        # max_depth=None has no explicit depth cap; 6 allows at most 6 split levels.
        # min_samples_leaf=1 or 3 sets the minimum wines per end node; larger leaves can limit overfitting.
        # CV compares the 8 combinations of these manually listed settings.
        {'n_estimators': [100, 200], 'max_depth': [None, 6], 'min_samples_leaf': [1, 3]},
        X_train, y_train, scale=False,  # Use training data only and skip scaling because tree models do not require it.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Random Forest', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # RBF network
    params, score = tune_rbf_network(X_train, y_train)  # Choose RBF network settings by five-fold CV on training data.
    _, predictions = train_rbf_network(  # Refit the RBF network with the selected settings and predict the fixed test set.
        X_train_scaled, X_test_scaled, y_train,  # Pass scaled training inputs, scaled test inputs, and training answers.
        n_centers=params['n_centers'], gamma=params['gamma'], C=params['C'],  # Use the selected centre count, RBF gamma, and SVM C.
    )  # Finish this function call.
    record_result('RBF network', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # SOM + RBF
    params, score = tune_som_rbf(X_train, y_train)  # Choose SOM + RBF settings using only training-data cross-validation.
    _, _, predictions = train_som_rbf(  # Refit SOM + RBF with the selected settings and predict the test set.
        X_train_scaled, X_test_scaled, y_train,  # Pass scaled training inputs, scaled test inputs, and training answers.
        map_size=params['map_size'], gamma=params['gamma'], C=params['C'],  # Use the selected SOM grid size, RBF gamma, and SVM C.
    )  # Finish this function call.
    record_result('SOM + RBF', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # FFNN
    params, score = tune_ffnn(X_train, y_train)  # Choose the FFNN learning rate and number of epochs using training-data CV.
    tf_model = create_ffnn(  # Build a fresh FFNN for the final fit using the chosen settings.
        [X_train_scaled.shape[1]], len(np.unique(y_train)),  # Use the number of input features and the number of different target classes.
        # Use the weight-update size selected by the highest mean CV macro-F1, rather than the initial 0.001 automatically.
        learning_rate=params['learning_rate'],
    )  # Finish this function call.
    # Use the epoch count selected by CV: each epoch is one full pass through all training rows.
    # Refit on the whole training set, not just four folds. verbose=0 hides progress messages.
    tf_model.fit(X_train_scaled, y_train, epochs=params['epochs'], verbose=0)
    predictions = tf_model.predict(X_test_scaled, verbose=0).argmax(axis=1)  # Choose the most probable class for each test wine.
    record_result('FFNN', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # saving results
    results_df = pd.DataFrame(results)  # Convert the accumulated model summaries into a table.
    pd.DataFrame(reports).to_csv('results/classification_reports.csv', index=False)  # Save all class-report rows without adding a separate row-number column.
    baseline = results_df[results_df['version'] == 'baseline'][['model', 'accuracy', 'macro_f1']].rename(columns={'accuracy': 'baseline_accuracy', 'macro_f1': 'baseline_macro_f1'})  # Select baseline model names and test metrics; give their metric columns the baseline_ prefix.
    tuned = results_df[results_df['version'] == 'tuned'][['model', 'accuracy', 'macro_f1', 'parameters', 'cv_macro_f1']].rename(columns={'accuracy': 'tuned_accuracy', 'macro_f1': 'tuned_macro_f1'})  # Select tuned metrics, chosen settings, and CV scores; give test metric columns the tuned_ prefix.
    comparison = baseline.merge(tuned, on='model', how='left')  # Join baseline and tuned rows by model name; keep baseline-only models such as Dummy.
    comparison.to_csv('results/comparison.csv', index=False)  # Save the comparison with baseline and tuned metrics side by side.
