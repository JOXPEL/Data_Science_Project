# Adult Census Income Prediction

A Machine Learning project that analyzes demographic and employment data to predict whether an individual's annual income exceeds **$50,000**.

The project uses the **Adult Census Income Dataset** and implements multiple classification algorithms, compares their performance, and presents the results through an interactive desktop dashboard built with CustomTkinter.

## Project Overview

The main objective is to build and evaluate machine learning models that classify individuals into two income categories:

- `0` — Income ≤ $50K
- `1` — Income > $50K

The project follows a complete machine learning workflow, starting with data exploration and preprocessing, followed by model training, evaluation, and visualization.

## Project Workflow

### 1. Data Loading
- Load the original Adult Census Income dataset.
- Assign column names to the dataset.
- Inspect its structure, dimensions, and data types.

### 2. Exploratory Data Analysis (EDA)
Visualize the original dataset to understand its characteristics, including:
- Income distribution.
- Age distribution.
- Education distribution.
- Working hours compared with income categories.

### 3. Data Preprocessing
- Create a clean copy of the original dataset.
- Replace missing-value markers (`?`) with `NaN`.
- Remove duplicate records.
- Handle missing categorical values using an `Unknown` category.
- Encode the target variable.
- Separate features (`X`) and target (`y`).
- Split the dataset into training and testing sets.
- Apply categorical encoding and numerical feature scaling.

### 4. Model Training

Three classification algorithms were implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

### 5. Model Evaluation

The models were evaluated using multiple classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Since the dataset contains imbalanced income classes, evaluation does not rely on accuracy alone.

## Model Results

The following results were obtained during model evaluation:

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) |
|---|---:|---:|---:|---:|
| Logistic Regression | 85.68% | 74% | 62% | 68% |
| Decision Tree | 86.43% | 79% | 60% | 68% |
| Random Forest | 86.31% | 82% | 56% | 66% |

**Key Observation:**

The Decision Tree achieved the highest overall accuracy, while Random Forest achieved the highest precision for the higher-income class. Logistic Regression achieved the highest recall for that class.

These results highlight the importance of considering multiple evaluation metrics when comparing classification models.

## Interactive GUI Dashboard

The project includes a desktop dashboard developed using **CustomTkinter**.

The dashboard provides four main sections:

1. **Dashboard:** Displays an overview of the project and dataset statistics.
2. **Data Visualization:** Presents visual comparisons of the original and cleaned data.
3. **Preprocessing:** Summarizes the data preparation workflow.
4. **Models & Evaluation:** Allows users to select a trained model and explore its evaluation metrics and confusion matrix.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- CustomTkinter
- Joblib
- Jupyter Notebook

## Project Structure

```text
Adult-Income-Prediction/
│
├── main.py
├── project_data.pkl
├── README.md
│
├── dataset/
│   └── adult.data
│
└── notebooks/
    └── machine_learning_project.ipynb
```

*The notebook and dataset filenames/folders may differ depending on the repository organization.*

## Installation & Usage

### 1. Clone the repository

```bash
git clone <repository-url>
cd Adult-Income-Prediction
```

### 2. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn customtkinter joblib
```

### 3. Prepare the project data

Run the Jupyter Notebook to perform preprocessing, train the models, evaluate their performance, and save the required project artifacts as:

```text
project_data.pkl
```

Place the generated file in the same directory as `main.py`.

### 4. Run the GUI

```bash
python main.py
```

## Dataset

The project uses the **Adult Census Income Dataset**, which contains demographic and employment-related information used to predict income categories.

Dataset source:

[UCI Machine Learning Repository — Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)

## Future Improvements

- Experiment with additional classification algorithms.
- Improve recall for the higher-income class.
- Apply hyperparameter tuning.
- Add interactive prediction functionality to the GUI.
- Improve model interpretation using feature importance and explainability techniques.

## Authors

Developed as a university Machine Learning project by a team of three students at **Menoufia National University — Faculty of Computers and Artificial Intelligence**.

---

**Machine Learning Project | Adult Census Income Classification**
