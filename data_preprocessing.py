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
    model.fit(X_train_scaled, y_train, epochs=500, verbose=0)  # Train the FFNN for 500 passes through the training data; hide the progress output.
    predictions = model.predict(X_test_scaled, verbose=0).argmax(axis=1)  # Get class probabilities and choose the class with the highest probability for each test row.
    record_result('FFNN', 'baseline', y_test, predictions, results, reports,  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.
                  parameters={'epochs': 500, 'learning_rate': 0.001})  # Record the initial FFNN training settings with its results.

    # RBF network: centers are selected using training data only
    _, predictions = train_rbf_network(X_train_scaled, X_test_scaled, y_train)  # Train the RBF network and get test predictions; _ ignores the returned classifier.
    record_result('RBF network', 'baseline', y_test, predictions, results, reports,  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.
                  parameters={'n_centers': 3, 'gamma': 0.2, 'C': 1})  # Record the initial number of RBF centres, width setting gamma, and SVM setting C.

    # SOM + RBF
    _, _, predictions = train_som_rbf(X_train_scaled, X_test_scaled, y_train)  # Train SOM + RBF and get test predictions; ignore the returned SOM and classifier.
    record_result('SOM + RBF', 'baseline', y_test, predictions, results, reports,  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.
                  parameters={'map_size': (5, 5), 'gamma': 0.1, 'C': 1})  # Record the initial SOM grid size, RBF gamma, and SVM C.

    # tune on train first. evaluate on test only after the best parameters are chosen
    print()  # Print a blank line to separate console sections.
    print('Tuning: five-fold CV on train, selection by macro-F1')  # Mark tuning; choose settings using training-data cross-validation, not the test set.

    # Logistic Regression
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Logistic Regression', LogisticRegression(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'C': [0.1, 1, 10], 'class_weight': [None, 'balanced']},  # Try different regularization strengths and optional weights for imbalanced classes.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Logistic Regression', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Perceptron
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Perceptron', Perceptron(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'eta0': [0.01, 0.1, 1], 'penalty': [None, 'l2']},  # Try different learning rates and no penalty or an L2 weight penalty.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Perceptron', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # MLP
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'MLP', MLPClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'hidden_layer_sizes': [(30,), (50,), (100,)], 'alpha': [0.0001, 0.01], 'max_iter': [1000]},  # Try one hidden layer with 30, 50, or 100 neurons and two penalty strengths; allow 1000 iterations.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('MLP', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Linear SGD
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Linear SGD', SGDClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'loss': ['hinge', 'log_loss'], 'alpha': [0.0001, 0.001, 0.01]},  # Try two training loss functions and three regularization strengths.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Linear SGD', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Linear SVM
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Linear SVM', svm.SVC(kernel='linear', random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'C': [0.1, 1, 10], 'class_weight': [None, 'balanced']},  # Try different regularization strengths and optional weights for imbalanced classes.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Linear SVM', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # RBF SVM
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'RBF SVM', svm.SVC(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'C': [0.1, 1, 10], 'gamma': ['scale', 0.01, 0.1], 'class_weight': [None, 'balanced']},  # Try C, RBF influence settings gamma, and optional class balancing.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('RBF SVM', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # KNN
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'KNN', KNeighborsClassifier(),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'n_neighbors': [3, 5, 10, 15], 'weights': ['uniform', 'distance']},  # Try 3, 5, 10, or 15 neighbours with equal votes or stronger votes for closer neighbours.
        X_train, y_train,  # Pass training inputs and answers only; the fixed test set is not used for tuning.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('KNN', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Decision Tree
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Decision Tree', tree.DecisionTreeClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'criterion': ['gini', 'entropy'], 'max_depth': [None, 4, 8], 'min_samples_leaf': [1, 5]},  # Try two split measures, different tree depth limits, and minimum leaf sizes.
        X_train, y_train, scale=False,  # Use training data only and skip scaling because tree models do not require it.
    )  # Finish this function call.
    predictions = model.predict(X_test)  # Predict one class code for each test row, in the same row order as X_test.
    record_result('Decision Tree', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # Random Forest
    model, params, score = tune_classifier(  # Try parameter combinations and get the refitted best model, settings, and mean CV score.
        'Random Forest', RandomForestClassifier(random_state=42),  # Pass the model name and an untrained starting classifier to the parameter search.
        {'n_estimators': [100, 200], 'max_depth': [None, 6], 'min_samples_leaf': [1, 3]},  # Try 100 or 200 trees, unrestricted or limited depth, and two minimum leaf sizes.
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
        learning_rate=params['learning_rate'],  # Use the learning rate selected by cross-validation.
    )  # Finish this function call.
    tf_model.fit(X_train_scaled, y_train, epochs=params['epochs'], verbose=0)  # Train on all training rows for the selected number of epochs; hide progress output.
    predictions = tf_model.predict(X_test_scaled, verbose=0).argmax(axis=1)  # Choose the most probable class for each test wine.
    record_result('FFNN', 'tuned', y_test, predictions, results, reports, params, score)  # Calculate test metrics, add report and summary rows to the lists, and save the matrix for this model.

    # saving results
    results_df = pd.DataFrame(results)  # Convert the accumulated model summaries into a table.
    pd.DataFrame(reports).to_csv('results/classification_reports.csv', index=False)  # Save all class-report rows without adding a separate row-number column.
    baseline = results_df[results_df['version'] == 'baseline'][['model', 'accuracy', 'macro_f1']].rename(columns={'accuracy': 'baseline_accuracy', 'macro_f1': 'baseline_macro_f1'})  # Select baseline model names and test metrics; give their metric columns the baseline_ prefix.
    tuned = results_df[results_df['version'] == 'tuned'][['model', 'accuracy', 'macro_f1', 'parameters', 'cv_macro_f1']].rename(columns={'accuracy': 'tuned_accuracy', 'macro_f1': 'tuned_macro_f1'})  # Select tuned metrics, chosen settings, and CV scores; give test metric columns the tuned_ prefix.
    comparison = baseline.merge(tuned, on='model', how='left')  # Join baseline and tuned rows by model name; keep baseline-only models such as Dummy.
    comparison.to_csv('results/comparison.csv', index=False)  # Save the comparison with baseline and tuned metrics side by side.
