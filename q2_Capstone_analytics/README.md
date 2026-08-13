Project Files and Requirements

This project is organized into two Jupyter notebooks and one requirements.txt file. The two notebooks cover the complete Titanic analytics workflow, starting with data exploration and preparation and then moving into machine learning, model evaluation, and final model selection.

01_eda.ipynb

The 01_eda.ipynb notebook focuses on understanding and exploring the Titanic dataset before applying machine learning models.

The notebook starts by loading the dataset and examining its basic structure. It checks the number of rows and columns, reviews the available variables, examines data types, and identifies missing values.

The main work covered in this notebook includes data profiling, data quality checks, missing-value analysis, data cleaning, outlier detection, statistical analysis, correlation analysis, and visualization.

The notebook identifies missing values in columns such as age, embarked, embark_town, and deck. Different approaches are used depending on the amount of missing data and the usefulness of the column.

The age column is handled using median imputation because a significant portion of the values are missing and the distribution contains some extreme values. Using the median provides a more stable replacement than using the mean.

The small number of records with missing embarked and embark_town information are removed because the number of affected records is very small.

The deck column is removed because a very large percentage of its values are missing. The notebook also discusses why simply treating missing deck values as another category would not necessarily provide useful information.

The notebook then examines numerical variables such as age and fare. It uses the IQR method to identify potential outliers and looks at the distribution of the variables. The analysis shows that fare is strongly right-skewed because a relatively small number of passengers paid considerably higher fares than the majority.

The notebook also studies relationships between passenger characteristics and survival. Survival rates are compared by sex, passenger class, and the combination of sex and class.

The analysis shows a substantial difference between male and female survival rates. It also shows that passenger class has an important relationship with survival, with first-class passengers generally having higher survival rates than second- and third-class passengers.

Correlation analysis is performed on selected numerical variables to understand how the variables are related to one another. The notebook also explains why some derived or redundant variables are excluded from the correlation analysis.

Several visualizations are created to provide a clearer understanding of the data. These visualizations examine survival by class and sex, age by survival outcome, fare by class and survival, and the relationship between embarkation port and passenger class.

The notebook also performs a standardization check on numerical variables such as age and fare. This confirms that the variables have been transformed to a mean close to zero and a standard deviation of approximately one after standardization.

The purpose of this notebook is not simply to produce charts. It is used to understand the dataset, identify data-quality issues, determine appropriate cleaning decisions, and identify the patterns that may be useful when building machine learning models.

By the end of 01_eda.ipynb, the Titanic dataset has been explored and prepared for the modeling stage.

02_modeling.ipynb

The 02_modeling.ipynb notebook focuses on the machine learning part of the project. It takes the Titanic analysis further by preparing the data, training different models, comparing their performance, handling class imbalance, tuning the Random Forest model, performing a regression task, and selecting the final classification model.

The notebook first divides the data into training and testing datasets using an 80/20 stratified split. Stratification is used to maintain a similar proportion of survivors and non-survivors in both the training and testing datasets.

The preprocessing workflow treats numerical and categorical variables separately.

For numerical variables, missing values are handled using median imputation and the variables are scaled. For categorical variables, missing values are handled using the most frequent category and the resulting values are converted into numerical form using one-hot encoding.

The preprocessing steps are combined with the machine learning algorithms using a pipeline. This makes the workflow consistent and helps prevent data leakage because preprocessing is fitted using the training data rather than the test data.

The notebook evaluates three classification algorithms: Logistic Regression, Decision Tree, and Random Forest.

The models are compared using several evaluation metrics, including accuracy, precision, recall, F1 score, and AUC.

Confusion matrices and ROC curves are also used to provide a more detailed view of model performance.

The initial comparison shows that the Random Forest performs particularly well on the selected test set. It achieves the highest accuracy, recall, and F1 score among the initial classification models.

The notebook then examines the effect of class imbalance using Logistic Regression. The baseline model is compared with a version using class_weight='balanced' and another version using SMOTE.

The purpose of this comparison is to understand whether giving additional attention to the minority class can improve the model's ability to correctly identify survivors.

The results show that both class-imbalance approaches improve recall and F1 score, although the improvement comes with a reduction in precision. This provides a practical example of the trade-off between identifying more actual positive cases and increasing the number of false-positive predictions.

The next stage is Random Forest hyperparameter tuning. GridSearchCV is used to test different combinations of Random Forest parameters, including the number of estimators, maximum tree depth, and maximum features.

Five-fold cross-validation is used during the tuning process, with F1 score used as the primary scoring metric.

The best configuration from the search is then evaluated against the held-out test data. The notebook also compares the tuned Random Forest with the original Random Forest.

An important observation from the results is that tuning does not necessarily improve every evaluation metric on a particular test set. The tuned model performs better on some measures, particularly AUC and precision, while the untuned Random Forest produces a stronger F1 score and recall on the selected test set.

The notebook also contains a separate regression task in which fare is predicted using passenger-related variables such as passenger class, sex, age, family information, embarkation port, and survival.

The regression model is evaluated using MAE, RMSE, R², and Adjusted R².

Residual analysis is also performed to understand how the prediction errors behave across different fare levels. The analysis shows that the errors become considerably larger for higher predicted fares, indicating the presence of heteroscedasticity.

The notebook concludes with a comparison of the classification models and a final recommendation.

For this particular experiment, the untuned Random Forest is selected as the primary classification model because it provides the best overall combination of accuracy, recall, and F1 score among the tested models.

Logistic Regression remains a useful alternative when simplicity, precision, or AUC is more important. The tuned Random Forest is also considered useful when probability ranking and AUC are given greater importance.

The final Random Forest workflow is saved as a complete machine learning pipeline. The saved pipeline contains both the preprocessing steps and the trained classifier.

The pipeline can subsequently be loaded and used with raw input data without requiring the preprocessing steps to be performed manually again.

The overall purpose of 02_modeling.ipynb is to demonstrate the complete machine learning workflow, from preparing the data and training models through evaluation, comparison, tuning, and saving the final model.

requirements.txt

The requirements.txt file contains the Python libraries required to run the two notebooks.

The project requires the following packages:

pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
joblib

Pandas is used for loading, cleaning, transforming, and analyzing the Titanic dataset.

NumPy is used for numerical operations and array-based calculations.

Matplotlib is used to create charts and visualizations during the exploratory analysis and model evaluation.

Seaborn is used for statistical visualizations and for creating plots that help identify patterns and relationships in the Titanic dataset.

SciPy provides scientific and statistical functionality used during the analysis.

Scikit-learn is the main machine learning library used in the project. It provides the preprocessing methods, train-test splitting, classification algorithms, evaluation metrics, pipelines, cross-validation, and hyperparameter tuning functionality used in the modeling notebook.

Joblib is used to save and reload the trained machine learning pipeline.

All the required libraries can be installed together using the following command:

pip install -r requirements.txt

After installing the dependencies, the project can be followed in sequence. The 01_eda.ipynb notebook is used first to understand, clean, and explore the Titanic dataset. The 02_modeling.ipynb notebook then uses the prepared data to build, evaluate, compare, and save the machine learning models.