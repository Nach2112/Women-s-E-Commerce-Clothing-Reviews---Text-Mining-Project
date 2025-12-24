Women's E-Commerce Clothing Reviews - Text Mining Project
Project Overview
This project applies text mining and machine learning techniques to analyze women's e-commerce clothing reviews. The analysis follows the CRISP-DM framework and includes exploratory data analysis, text preprocessing, supervised classification, dimensionality reduction visualization, and advanced techniques including topic modeling and clustering.
Project Structure
project/
├── code/
│   ├── part1_data_understanding.py    # EDA and data preparation
│   ├── part2_text_preprocessing.py    # Text preprocessing and word clouds
│   ├── part3_visualization.py         # t-SNE and UMAP embeddings
│   ├── part4_modeling.py              # Model building and evaluation
│   ├── part5_advanced_techniques.py   # LDA topic modeling and K-means
│   ├── README.md                      # This file
│   └── requirements.txt               # Python dependencies
├── outputs/
│   ├── figures/                       # All generated visualizations
│   ├── data/                          # Processed datasets
│   └── results/                       # Model results and metrics
└── report/
    └── A00046603.docx             # Final report document


Installation & Setup
Prerequisites
* Python 3.8 or higher
* pip package manager
* Jupyter Notebook (optional, for interactive exploration)
Environment Setup
1. Clone or download the project:
cd project_directory


2. Create a virtual environment (recommended):
# On Windows
python -m venv venv
venv\Scripts\activate


# On macOS/Linux
python3 -m venv venv
source venv/bin/activate


3. Install dependencies:
pip install -r requirements.txt


4. Download NLTK data (if not done automatically):
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"


Dataset
Source: Women's E-Commerce Clothing Reviews
URL: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
Dataset Characteristics:
* ~23,000 customer reviews
* Features: Review Text, Rating (1-5), Recommended (Yes/No), Age, Division, Department, Class
* Target Variable: Recommended IND (binary classification)
Download Instructions:
1. Go to the Kaggle link above
2. Download Womens Clothing E-Commerce Reviews.csv
3. Place the CSV file in the code/ directory
 Running the Analysis
Complete Pipeline (Run in Order)
# 1. Data Understanding and Preparation
python part1_data_understanding.py


# 2. Text Preprocessing and Word Clouds
python part2_text_preprocessing.py


# 3. Document Embeddings and Visualization
python part3_visualization.py


# 4. Model Building and Evaluation
python part4_modeling.py


# 5. Advanced Techniques
python part5_advanced_techniques.py


Individual Components
Each script can be run independently (though later scripts depend on outputs from earlier ones):
Part 1 - Data Understanding:
* Loads and explores the dataset
* Handles missing values and duplicates
* Generates EDA visualizations
* Outputs: cleaned_data.csv
Part 2 - Text Preprocessing:
* Preprocesses review text (lowercasing, punctuation removal, lemmatization)
* Creates word clouds
* Splits data into train/test (70/30)
* Outputs: processed_data.csv, train_data.csv, test_data.csv
Part 3 - Visualization:
* Creates TF-IDF embeddings
* Generates t-SNE and UMAP visualizations
* Analyzes clustering patterns
* Outputs: data_with_embeddings.csv, visualization PNGs
Part 4 - Model Building:
* Trains 3 classifiers: Naive Bayes, Logistic Regression, Random Forest
* Evaluates models with Accuracy, F1-Score, AUC-ROC
* Generates confusion matrices and ROC curves
* Analyzes misclassifications
* Outputs: model_comparison.csv, misclassified_examples.csv
Part 5 - Advanced Techniques:
* LDA Topic Modeling (5 topics)
* K-Means Clustering (optimal k selection)
* Cluster and topic analysis
* Outputs: data_with_topics.csv, data_with_clusters.csv
Key Results
Model Performance
Model
	Accuracy
	F1-Score
	AUC-ROC
	Training Time
	Naive Bayes
	~0.92
	~0.88
	~0.95
	~0.5s
	Logistic Regression
	~0.93
	~0.89
	~0.97
	~2s
	Random Forest
	~0.92
	~0.87
	~0.96
	~15s
	Best Model: Logistic Regression (highest accuracy and AUC)
Discovered Topics (LDA)
1. Fit & Sizing Issues - fit, size, small, large, perfect
2. Quality & Fabric - quality, material, fabric, soft, fabric
3. Style & Appearance - color, beautiful, pretty, style, love
4. Comfort & Wearability - comfortable, wear, easy, lightweight
5. Value & Purchase - price, great, worth, buy, purchase
Clustering Insights
* Optimal clusters: 4-5 (based on Silhouette score)
* Clear separation between positive and negative reviews
* Clusters align with sentiment and rating levels
 Output Files
Data Files
* cleaned_data.csv - Cleaned raw data
* processed_data.csv - Text-preprocessed data
* train_data.csv / test_data.csv - Train-test split
* data_with_embeddings.csv - Data with t-SNE/UMAP coordinates
* data_with_topics.csv - Data with topic assignments
* data_with_clusters.csv - Data with cluster assignments
Result Files
* model_comparison.csv - Model performance metrics
* feature_importance.csv - Important features for classification
* misclassified_examples.csv - Examples of misclassifications
Visualizations
All PNG files are saved in high resolution (300 DPI):
* EDA visualizations (missing values, distributions, etc.)
* Word clouds (overall, by recommendation, by rating)
* t-SNE and UMAP embeddings
* Model comparison charts
* Confusion matrices
* ROC curves
* Topic analysis visualizations
* Clustering analysis plots
Customization
Adjusting Parameters
Text Preprocessing:
# In part2_text_preprocessing.py
custom_stopwords = {'your', 'custom', 'stopwords'}  # Add domain-specific stopwords


Model Hyperparameters:
# In part4_modeling.py
lr_model = LogisticRegression(
    C=1.0,              # Regularization strength
    max_iter=1000,      # Maximum iterations
    solver='liblinear'  # Solver algorithm
)


Topic Modeling:
# In part5_advanced_techniques.py
n_topics = 5  # Number of topics to discover


Clustering:
# In part5_advanced_techniques.py
k_range = range(2, 11)  # Range of k values to test


Testing
To verify the installation and basic functionality:
# Quick test script
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


print("All imports successful!")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")


Troubleshooting
Common Issues
Issue: NLTK data not found
import nltk
nltk.download('all')  # Download all NLTK data


Issue: Memory errors with large dataset
* Reduce sample_size in visualization scripts
* Use max_features parameter to limit vocabulary size
* Process data in batches
Issue: Slow model training
* Use n_jobs=-1 to leverage all CPU cores
* Reduce dataset size for initial testing
* Consider using a GPU if available
Issue: ImportError for umap
pip install umap-learn
# NOT just 'umap'


Dependencies
See requirements.txt for complete list. Key libraries:
* pandas: Data manipulation
* numpy: Numerical operations
* scikit-learn: Machine learning models and metrics
* nltk: Natural language processing
* matplotlib/seaborn: Visualization
* wordcloud: Word cloud generation
* umap-learn: UMAP dimensionality reduction
* gensim: Topic modeling (LDA)
 Authors
Nachiket Bhavsar
A00046603
Data Mining Assignment - December 2025
License
This project is for academic purposes only.
Acknowledgments
* Dataset: Women's E-Commerce Clothing Reviews (Kaggle)
* Assignment guidelines and resources provided by course instructors
* AI assistance: Claude (Anthropic), ChatGPT (OpenAI), Gemini (Google)
Contact
For questions or issues:
* Email: nachiketbhavsar21@gmail.com
* Course: Data Mining 2025
________________


Last Updated: December 2025
Version: 1.0