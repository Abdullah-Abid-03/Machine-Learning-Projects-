
### Exploratory Data Analysis (EDA)

Performed EDA on the dataset to understand its structure and patterns. Outliers were analyzed using the **IQR** method. The data distribution showed that **'MonthlyCharges'** follows a normal distribution, while **'TotalCharges'** is right-skewed.

### Feature Engineering

A new feature, **'AvgMonthlySpend'**, was introduced to represent the average spending of each user. This feature captures customer behavior more accurately, as many users start with a basic package and later upgrade or downgrade based on service experience.

The 'CustomerID' column was dropped since it’s irrelevant for model training.
Customer tenure was grouped into years and labeled accordingly, then transformed into a numeric form using One-Hot Encoding (OHE).
A **ColumnTransformer** was used to apply multiple encodings simultaneously for efficient preprocessing.

### Pre-Modeling Data Checks

Before training the model, several data checks were performed:

* **Multicollinearity** and **Variance Inflation Factor (VIF)** were analyzed.
* A **correlation matrix** was created to visualize feature relationships (before and after encoding).
* **Class imbalance** was examined — 73% non-churners (0) and 26% churners (1).

To address the imbalance, **SMOTE** and **class weight balancing** techniques were applied to improve model performance and the confusion matrix results.

### Feature Selection

Feature selection was performed using **SelectKBest** from *scikit-learn*, identifying the top **7 most relevant features** for training. These selected features were used in the Logistic Regression model.

### Model Training and Evaluation

Two models were trained and evaluated:

* **Logistic Regression** achieved an accuracy of **0.495** after balancing the dataset.
* **XGBoost** achieved a higher accuracy of **0.66**.

Finally, feature importance was analyzed to determine which features had the most impact on the **XGBoost** model’s performance.
