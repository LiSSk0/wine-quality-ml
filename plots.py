from pathlib import Path  # Use path objects to create folders and work with output filenames.

import matplotlib.pyplot as plt  # Import plotting tools for displaying and closing figures.
from matplotlib.figure import Figure  # Import a figure that can be saved without opening a window.
import numpy as np  # Use NumPy for arrays, unique class labels, averages, and standard deviations.
from sklearn.metrics import confusion_matrix  # Import the function that counts correct and incorrect class predictions.


# LabML7_RBF.py
def plot_confusion_matrix(y_true, y_pred, title, output_path, show=False, cmap="coolwarm"):  # Draw and save a confusion matrix; optionally display it in a window.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])  # Count actual versus predicted classes; rows are true classes and columns are predictions.
    fig = plt.figure(figsize=(7, 6)) if show else Figure(figsize=(7, 6))  # Create a 7 by 6 inch figure; use a window-capable figure only when requested.
    try:  # Draw and save inside this block; the finally block closes the figure even if an error occurs.
        ax = fig.add_subplot(111)  # Add one plotting area using the whole figure.
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)  # Show the counts as coloured squares without smoothing the cell boundaries.
        fig.colorbar(im, ax=ax)  # Add a colour scale so cell colours can be read as counts.
        for i in range(cm.shape[0]):  # Go through each row, representing an actual class.
            for j in range(cm.shape[1]):  # Go through each column, representing a predicted class.
                ax.text(  # Write the count in the centre of this matrix cell.
                    j, i, cm[i, j], ha="center", va="center",  # Place this cell count at column j and row i, centred horizontally and vertically.
                    color="white" if cm[i, j] > cm.max() / 2 else "black",  # Choose white or black text based on the cell count.
                    fontsize=12, fontweight="bold",  # Use bold 12-point text for the numbers inside cells.
                )  # Finish this function call.
        ax.set_xlabel("Predicted class")  # Label the horizontal axis with the predicted class.
        ax.set_ylabel("Actual class")  # Label the vertical axis with the actual class.
        ax.set_title(title)  # Put the model name and version above the matrix.
        ax.set_xticks(np.arange(3), ["low", "medium", "high"])  # Name the three prediction columns low, medium, and high.
        ax.set_yticks(np.arange(3), ["low", "medium", "high"])  # Name the three actual-class rows low, medium, and high.
        fig.tight_layout()  # Adjust spacing so labels fit inside the figure.
        output_path = Path(output_path)  # Convert the filename string into a path object.
        output_path.parent.mkdir(parents=True, exist_ok=True)  # Create any missing output folders; existing folders are allowed.
        fig.savefig(output_path, dpi=200, bbox_inches="tight")  # Save the PNG at 200 dots per inch and trim unnecessary outer margins.
        if show:  # Open a plot window only when show is True.
            plt.show()  # Display the figure window.
        return output_path  # Return the path of the saved image.
    finally:  # Always run this cleanup, whether saving succeeded or failed.
        plt.close(fig)  # Close the figure to release plotting resources.
