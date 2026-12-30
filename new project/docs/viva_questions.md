# Viva Questions and Answers

1. **What is fake news detection?**  
   It is the task of classifying news content using features and patterns learned from labelled examples. This project is a text classifier, not a fact-checking engine.

2. **What is NLP?**  
   Natural Language Processing is a field of AI that enables computers to process and analyse human language.

3. **What is tokenization?**  
   Splitting text into smaller units such as words or tokens.

4. **What is TF-IDF?**  
   Term Frequency–Inverse Document Frequency weights terms based on their frequency in a document and rarity across the corpus.

5. **Why use TF-IDF?**  
   It converts text into numerical features that traditional machine-learning algorithms can process.

6. **What is supervised learning?**  
   Learning a mapping from input examples to known target labels.

7. **Why compare multiple algorithms?**  
   Different algorithms can perform differently on the same dataset. Comparison helps select a model using held-out evaluation metrics.

8. **What is Logistic Regression?**  
   A supervised classification algorithm that models class probabilities using a logistic function.

9. **What is Naive Bayes?**  
   A probabilistic classifier based on Bayes' theorem with a conditional-independence assumption.

10. **What is SVM?**  
    Support Vector Machine finds a decision boundary that separates classes; LinearSVC is suitable for sparse text features.

11. **What is overfitting?**  
    When a model learns training-specific patterns and performs poorly on unseen data.

12. **What is a confusion matrix?**  
    A table comparing actual and predicted class counts.

13. **Define precision.**  
    TP / (TP + FP). It measures how many predicted positives are actually positive.

14. **Define recall.**  
    TP / (TP + FN). It measures how many actual positives are detected.

15. **What is F1-score?**  
    The harmonic mean of precision and recall.

16. **Why use SQLite?**  
    It is a lightweight file-based relational database and does not require a separate database server.

17. **What is Streamlit?**  
    A Python framework for building interactive data and machine-learning web applications.

18. **Does the project use a paid API?**  
    No. Preprocessing, training, prediction and storage run locally.

19. **Can the system guarantee an article is true or false?**  
    No. It predicts dataset-learned language patterns and can make mistakes. Independent evidence checking is required.

20. **What are future enhancements?**  
    Multilingual data, source verification, temporal validation, calibrated probabilities and explainability.
