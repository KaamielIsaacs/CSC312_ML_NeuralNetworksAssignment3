# 🧠 CSC312 – Machine Learning – Neural Networks Mini-Project

This repository contains the solution for the third and final assignment of the CSC312 Machine Learning course, focusing on the fundamental implementation of **Neural Networks (NN)**. The project involves building a multi-layer neural network from scratch using a vectorized approach to solve non-linear binary classification problems.

-----

## ✨ Project Overview and Goal

The primary goal of this mini-project is to implement the core mechanics of a feed-forward neural network for classification. This provides a deep, practical understanding of how data flows and how weights are learned within the network structure.

The project is executed within a single Jupyter Notebook (`CSC312 - Neural Networks Mini-Project.ipynb`) and uses external utility functions (`planar_utils.py`) for data handling and visualization.

-----

## 🛠️ Key Implementation Details

The Neural Network is built using **NumPy** for efficient, vectorized computations. The implementation covers all stages required for a functional NN model:

### 1\. Data Preparation

  * **One-Hot Encoding:** Implementation of a function to convert class labels ($Y$) into a one-hot-encoded matrix ($Y^{hat}$) for multi-class support.
  * **Data Splitting and Scaling:** The data is split into **Train**, **Cross-Validation (CV)**, and **Test** sets. Input features are standardized using `StandardScaler`.

### 2\. Network Structure and Initialization

  * **Layer Structure:** The network accepts an ordered list of node counts (`NS = [n_input, n_hidden_1, ..., n_output]`).
  * **Parameter Initialization ($\Theta$):** Weights are initialized using a random distribution (uniform between 0 and 1) for symmetry breaking.

### 3\. Core Network Functions

  * **Sigmoid Activation:** Implementation of the sigmoid function ($g(z) = 1 / (1 + e^{-z})$) as the activation function for hidden and output layers.
  * **Vectorized Forward Propagation:** Implementation of the forward pass to compute the activation values ($A$) and weighted inputs ($Z$) for all layers, including the essential **bias unit** addition at each layer (except the output layer).
  * **Cost Function (To be completed):** Implementation of the regularized cost function for the NN.
  * **Backpropagation (To be completed):** Implementation of the backpropagation algorithm to calculate the partial derivatives ($\Delta$) required for weight updates.
  * **Training Loop (To be completed):** Execution of gradient descent to optimize the $\Theta$ parameters.

-----

## 📂 Data Sets

The project utilizes several synthetic 2-feature, 2-class data sets, which require a non-linear decision boundary to classify accurately. The data is generated on-the-fly via the `load_extra_datasets()` function.

| Dataset | Description | Recommended Status |
| :--- | :--- | :--- |
| `noisy_moons` | Two inter-locking crescent shapes. | **Recommended Default** |
| `noisy_circles` | Concentric circles of data points. | Optional |
| `blobs` | Gaussian clusters of data. | Optional |
| `gaussian_quantiles` | Quantiles from a Gaussian distribution. | Optional |

-----

## 🚀 Setup and Execution

### Prerequisites

  * Python 3.x
  * The following libraries:
      * `numpy`
      * `pandas`
      * `scikit-learn`
      * `matplotlib` (for plotting)

### How to Run

1.  **Clone the Repository:**

    ```bash
    git clone [repository_url]
    cd [repository_name]
    ```

2.  **Install Dependencies:**

    ```bash
    pip install numpy pandas scikit-learn matplotlib
    ```

3.  **Launch Jupyter:**

    ```bash
    jupyter notebook
    ```

4.  **Open the Notebook:** Open the `CSC312 - Neural Networks Mini-Project.ipynb` file.

5.  **Run Cells:** Execute the notebook cells sequentially, focusing on completing the code sections marked by:

    ```python
    #FILL IN BELOW

    #STOP FILLING IN HERE
    ```
