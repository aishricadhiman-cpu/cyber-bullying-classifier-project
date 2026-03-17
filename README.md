# Cyberbullying Detection using Machine Learning

## Project Overview

---

Cyberbullying on social media platforms has become a major concern affecting millions of users worldwide. Detecting harmful or abusive content automatically can help platforms create safer digital environments.

This project builds a **machine learning based cyberbullying detection system** that classifies tweets into multiple cyberbullying categories. The model processes raw text, applies advanced **Natural Language Processing (NLP) preprocessing techniques**, and uses **TF-IDF features with machine learning classifiers** to detect bullying patterns in text.

The model predicts whether a tweet belongs to one of the following categories:

- Age-based cyberbullying  
- Ethnicity-based cyberbullying  
- Gender-based cyberbullying  
- Religion-based cyberbullying  
- Other cyberbullying  
- Not cyberbullying  

The goal of this project is to demonstrate how **NLP and machine learning can be used to automatically detect toxic or abusive language**, which can help social media platforms improve moderation systems and protect users from online harassment.

## Project Architecture / Workflow

---

The project follows a structured machine learning pipeline from raw data to final model deployment.

1. Load the dataset
2. Perform dataset overview and inspection
3. Conduct Exploratory Data Analysis (EDA)
4. Analyze class distribution
5. Analyze text length across categories
6. Split dataset into training and testing sets
7. Encode output labels
8. Perform text preprocessing
9. Convert text into numerical features using TF-IDF
10. Train multiple machine learning models
11. Perform hyperparameter tuning using RandomizedSearchCV
12. Select the best performing model
13. Evaluate model performance using multiple metrics
14. Analyze class-wise prediction performance
15. Save the trained model for inference

---
## Dataset Loading

___

The first step of the project involves loading the dataset containing labeled tweets related to cyberbullying. The dataset includes two main columns:

- **tweet_text** – The text content of the tweet.
- **cyberbullying_type** – The category label indicating the type of cyberbullying present in the tweet.

The dataset contains approximately **47,000 tweets**, each labeled into one of six categories of cyberbullying.

Before proceeding with analysis and model training, the dataset was inspected to understand its structure, including the number of records, column types, and overall data quality. This step ensures that the dataset is properly loaded and ready for further preprocessing and analysis.

---

## Exploratory Data Analysis (EDA)

---
Before building the machine learning model, exploratory data analysis was performed to understand the dataset distribution and textual characteristics of tweets. This step helps identify potential patterns and ensures the data is suitable for training a classification model.

### Class Distribution

The following plot shows the distribution of tweets across the six cyberbullying categories.

![Class Distribution](images/Class_distribution.png)

**Observations**

- The dataset is **balanced across all six categories**.
- Each cyberbullying type contains roughly the same number of samples.
- Because the dataset is balanced, **accuracy is a reliable evaluation metric** for model selection.
- Balanced data helps prevent the model from becoming biased toward specific classes.

---

### Average Text Length by Cyberbullying Category

The following plot shows the **average tweet length for each cyberbullying category**.

![Average Text Length](images/Average_Text_Length_by_Cyberbullying_Category.png)

**Observations**

- **Religion-related cyberbullying tweets tend to be the longest**, indicating more descriptive or contextual language.
- **Age-related bullying tweets** also show relatively high text length.
- **Non-cyberbullying tweets are generally shorter**, suggesting that bullying tweets often contain longer and more detailed expressions.
- Differences in text length highlight the importance of **proper preprocessing and feature extraction** before training the model.

---

## Train-Test Split and Label Encoding

After completing exploratory data analysis, the dataset was prepared for model training by splitting it into **training** and **testing** sets. This ensures that the model is evaluated on unseen data and helps measure its ability to generalize.

### Train-Test Split

The dataset was divided into two subsets:

- **Training Set (80%)** – Used to train the machine learning models.
- **Testing Set (20%)** – Used to evaluate model performance on unseen data.

Separating the data in this way prevents the model from learning patterns from the testing data, which could otherwise lead to **data leakage** and overly optimistic evaluation results.

---

### Label Encoding

Machine learning algorithms require numerical inputs, so the target variable **`cyberbullying_type`** was converted from categorical labels into numerical values using **LabelEncoder** from `scikit-learn`.

For example:

| Original Label | Encoded Value |
|---------------|--------------|
| age | 0 |
| ethnicity | 1 |
| gender | 2 |
| not_cyberbullying | 3 |
| other_cyberbullying | 4 |
| religion | 5 |

Label encoding allows the classification models to process the target labels while still preserving the mapping between numerical predictions and their original category names.

## Text Preprocessing

Raw text data from social media often contains noise such as slang words, spelling errors, special characters, and unnecessary punctuation. To improve model performance, several **Natural Language Processing (NLP) preprocessing techniques** were applied to clean and normalize the tweet text before feature extraction.

The preprocessing pipeline includes the following steps:

### 1. Lowercasing
All text was converted to lowercase to ensure uniformity and avoid treating the same words differently due to capitalization.

### 2. Regular Expression Cleaning
Regular expressions (`re` library) were used to remove unwanted elements from the tweets, such as:
- URLs
- HTML tags
- Mentions (@username)
- Hashtags
- Emojis
- Special characters and punctuation
- Extra whitespace

### 3. Slang Normalization
Many tweets contain informal language or internet slang. A slang normalization step was applied to convert slang words into their standard forms to improve text consistency.

### 4. Spelling Correction
Spelling errors were corrected using **SymSpell**, which helps normalize incorrectly spelled words and improves the quality of the textual data.

### 5. Tokenization and Stopword Removal
The cleaned text was processed using **spaCy** to tokenize the sentences into words. During this process, common **stopwords** (such as "the", "is", "and") were removed because they carry little semantic meaning for classification.

### 6. Lemmatization
Lemmatization was performed using **spaCy** to convert words into their base forms. This reduces vocabulary size and helps the model focus on the core meaning of words.

---

### Preprocessing Function

All preprocessing steps were combined into a single reusable function: src/preprocess.py

This function ensures that every tweet undergoes the **same preprocessing pipeline**, maintaining consistency during both training and prediction.

The preprocessing function is implemented in: 
This reduces vocabulary size and helps the model focus on the core meaning of words.

---

## Feature Engineering and Machine Learning Pipeline

After preprocessing the tweets, the cleaned text was converted into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**. TF-IDF represents text as numerical vectors based on the importance of words in each tweet relative to the entire dataset.

In this project, TF-IDF was configured with:

- **max_features = 5000** to limit the vocabulary size to the most informative words.
- **ngram_range = (1, 2)** to include both single words (unigrams) and two-word phrases (bigrams), allowing the model to capture meaningful expressions related to cyberbullying.

---

### Machine Learning Pipeline

A **Scikit-learn Pipeline** was created to organize the workflow and ensure that feature transformation and model training are applied consistently.

The pipeline consists of two main components:

1. **TF-IDF Vectorizer** – Converts the preprocessed text into numerical feature vectors.
2. **Classifier** – A placeholder model that is later replaced during hyperparameter tuning.

Using a pipeline helps maintain a **clean and reproducible workflow**, prevents **data leakage**, and simplifies model training and evaluation.

---

## Model Training and Hyperparameter Tuning

After converting the preprocessed text into TF-IDF feature vectors, multiple machine learning algorithms were trained to identify the most effective model for cyberbullying classification.

The following classifiers were evaluated:

- **Multinomial Naive Bayes**
- **Logistic Regression**
- **Random Forest Classifier**
- **XGBoost Classifier**

These algorithms were selected because they perform well for **text classification problems with high-dimensional sparse features** produced by TF-IDF.

To find the optimal model configuration, **RandomizedSearchCV** with **cross-validation** was used. This method tests different combinations of model hyperparameters and selects the configuration that achieves the best performance.

Since the dataset is **balanced across all classes**, **accuracy** was used as the primary evaluation metric for selecting the best model.

After hyperparameter tuning, **XGBoost combined with TF-IDF features achieved the best performance** and was selected as the final model for cyberbullying detection.

## Model Evaluation

After selecting the best model through hyperparameter tuning, the model was evaluated on both the **training dataset** and the **testing dataset** to measure its performance and generalization ability.

Several evaluation metrics were used to assess the classifier:

- **Training Accuracy** – Measures how well the model fits the training data.
- **Testing Accuracy** – Indicates how well the model performs on unseen data.
- **Precision** – Measures the proportion of correctly predicted positive observations.
- **Recall** – Measures the model's ability to identify all relevant instances of each class.
- **F1 Score** – The harmonic mean of precision and recall, providing a balanced evaluation metric.

The evaluation results show that the model achieves **strong performance on unseen data**, indicating that the classifier is able to generalize well without significant overfitting.

Additionally, a **classification report** was generated to examine precision, recall, and F1-score for each cyberbullying category individually. This helps understand how well the model performs across different types of cyberbullying.

## Class-wise Model Performance

To better understand how the model performs across different cyberbullying categories, the **class-wise accuracy on the testing dataset** was analyzed. The following visualization shows the percentage of correctly classified tweets for each category.

![Class-wise Accuracy](images/class_wise_accuracy.png)

### Observations

- **Age-based cyberbullying** achieved the highest detection accuracy (~97%), indicating strong and distinctive textual patterns.
- **Religion-related cyberbullying** also shows high accuracy (~94%), suggesting that the language used in such tweets is easier for the model to identify.
- **Ethnicity-based cyberbullying** performs well (~92%), demonstrating consistent classification performance.
- **Gender-related cyberbullying** shows moderate accuracy (~84%), indicating slightly more variability in language patterns.
- **Other cyberbullying** and **non-cyberbullying** categories have comparatively lower accuracy (~60%), likely due to more ambiguous or diverse expressions in these tweets.

This class-wise analysis provides deeper insight into the model’s strengths and highlights categories where future improvements could be made.

## Business Applications

Cyberbullying detection systems can play an important role in maintaining safer online environments. A machine learning model like the one developed in this project can be integrated into various digital platforms to automatically detect and manage harmful content.

### Potential Applications

**Social Media Platforms**

- Automatically detect abusive or toxic comments in real time.
- Flag harmful tweets or posts before they spread widely.
- Improve content moderation systems and reduce manual moderation workload.

**Online Communities and Forums**

- Identify bullying or harassment in discussion forums.
- Help moderators take faster action against inappropriate content.

**Gaming Platforms**

- Monitor in-game chats and messaging systems to detect toxic behavior.
- Promote healthier gaming communities by discouraging harassment.

**Customer Support Platforms**

- Detect abusive or offensive messages directed toward support staff.
- Protect employees from toxic interactions while maintaining service quality.

### Business Impact

Implementing cyberbullying detection systems can help organizations:

- Improve **user safety and platform trust**
- Reduce **manual moderation costs**
- Maintain **community guidelines and brand reputation**
- Create **healthier digital communities**

By integrating automated moderation tools powered by machine learning, companies can proactively prevent harmful behavior and improve the overall user experience.

## Project Structure

The project is organized into multiple directories to maintain a clean and modular workflow.
```bash
cyberbullying-classifier/
│
├── data/
│   └── cyberbullying_tweets.csv
│
├── images/
│   ├── Average_Text_Length_by_Cyberbullying.png
│   ├── Class_distribution.png
│   └── Class_wise_accuracy.png
│
├── models/
│   ├── cyberbullying_model.pkl
│   └── label_encoder.pkl
│
├── notebooks/
│   └── cyberbullying_eda_and_training.ipynb
│
├── src/
│   ├── preprocess.py
│   └── predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Directory Description

- **data/** – Contains the dataset used for training and analysis.
- **models/** – Stores the trained machine learning model and label encoder for prediction.
- **notebooks/** – Includes the Jupyter Notebook used for data exploration, preprocessing, model training, and evaluation.
- **notebooks/images/** – Contains visualizations generated during EDA and model evaluation.
- **src/** – Contains reusable Python scripts such as preprocessing and prediction logic.
- **requirements.txt** – Lists all Python dependencies required to run the project.
- **README.md** – Documentation explaining the project workflow, methodology, and results.
- **.gitignore** – Specifies files that should not be tracked by Git.

## Technologies Used

The project was implemented using the following technologies and libraries:

- **Python** – Core programming language used for the project.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical computations.
- **Scikit-learn** – Machine learning models, pipelines, and hyperparameter tuning.
- **XGBoost** – Gradient boosting model used as the final classifier.
- **spaCy** – Natural Language Processing tasks such as tokenization and lemmatization.
- **SymSpell** – Spelling correction for noisy text data.
- **Regular Expressions (re)** – Text cleaning and normalization.
- **Matplotlib & Seaborn** – Data visualization and analysis.
- **Joblib** – Saving and loading trained machine learning models.

---

## Future improvements could include:

- Using deep learning models such as **LSTM or Transformers**
- Expanding the dataset for better generalization
- Implementing real-time detection through **API or web applications**

Overall, this project highlights the practical application of machine learning in **building automated content moderation systems to combat cyberbullying online**.

## Conclusion

This project demonstrates how **Natural Language Processing (NLP) and machine learning techniques can be applied to detect cyberbullying in social media text**. By combining advanced preprocessing techniques with effective machine learning models, the system is able to identify harmful content with strong performance.

The project includes a complete machine learning workflow:

- Data exploration and analysis
- Text preprocessing and normalization
- Feature extraction using TF-IDF
- Model training and hyperparameter tuning
- Performance evaluation and visualization
- Model deployment for prediction

Among the evaluated models, **XGBoost combined with TF-IDF features achieved the best performance**, demonstrating its effectiveness for text classification tasks.

Such systems can help **social media platforms, online communities, and digital businesses automatically detect harmful or abusive language**, enabling faster moderation and creating safer online environments for users.
