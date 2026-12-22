# Sources

## Dataset

Iranian Churn (2020). UCI Machine Learning Repository. [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). [Original archive](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We renamed the CSV and kept its contents. We normalized spaces in column names in memory.

## Course material

An-Najah National University, Computer Engineering, Data Mining and Machine Learning. These are the lecture files supplied for this semester. Numbering follows the file pages or slides.

| Lecture | Location | Use in the project |
|---|---|---|
| 01. Introduction to Data Mining | Slide 70 | CRISP-DM and the order of the report |
| 02. Fundamentals of Data Mining | Slides 38 and 46 | Supervised classification and model families |
| 03. Data Understanding and Preprocessing | Slides 27–29, 48–51, 63–79 | Stratification, imputation, scaling and feature selection |
| 04. Modelling and Evaluation | Slides 22–29, 34–41, 54–65 | Logistic regression, SVM, underfitting, overfitting, cross-validation and grid search |
| 05. Classification and Decision Tree | Slides 50–55 and 76–98 | Gini, confusion matrix, thresholds, precision, recall, F1, ROC-AUC and baseline |
| 05.1. KNN | Slides 8–18 | Distances, voting and the x = 5 example |
| Building a Decision Tree | Slides 14–19 | Weighted impurity of two leaves |
| 06. Ensemble Learning | Slides 18–23 | Bagging and Random Forest |
| Copy of PCA | Slides 21–28 | Centering, covariance and principal components |
| Clustering | Slides 2 and 18 | Background only. We had a known target, so clustering was unnecessary. |

The semester brief defines the tasks and required deliverables. The 5 to 1 cost assumption, ten form fields, profile groups and stress test sizes are project choices. The local experiment produced the reported model scores.

## Reproduction notes

The report and CSVs describe the original Windows run. Linux reproduced the split, selected forest, cutoff, all 631 forest scores and stress-test decisions. With equal KNN neighbor distances, scikit-learn can select a different neighbor on another platform. The Linux check matched 2,501 majority and 2,513 weighted predictions rather than 2,500 and 2,512; one final KNN prediction changed (cost 81 rather than 82). The forest results were unchanged. Course references were retained as supplied; the lecture PDFs were not included in the handoff.

Use Python 3.12 and the pinned requirements. Run python evaluation.py to regenerate the model and result CSVs, and python plots.py for the figures. These commands overwrite the saved results; use a separate copy if you want to keep the original run. The preserved Git history predates the final packaging changes.
