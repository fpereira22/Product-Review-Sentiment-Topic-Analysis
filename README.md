

# 💬 Product Review Sentiment Analysis & Topic Modeling

This project performs Natural Language Processing (NLP) on customer product reviews to extract insights regarding sentiment and key discussion themes.

---

## 📖 Table of Contents

* [Project Goal](#-project-goal)
* [Dataset](#-dataset)
* [Methodology](#-methodology)
* [Text Preprocessing](#-text-preprocessing)
* [Sentiment Analysis](#-sentiment-analysis)
* [Topic Modeling](#-topic-modeling)
* [Results](#-results)
* [How to Run](#-how-to-run)
* [Tools Used](#-tools-used)
* [Conclusion](#-conclusion)

---

## 🎯 Project Goal

The primary objectives of this project are:

1. **Sentiment Analysis:** To automatically determine the overall sentiment (Positive, Negative, Neutral) expressed in customer reviews.
2. **Topic Modeling:** To uncover the underlying themes or topics that customers frequently discuss in their reviews, providing deeper insights into specific aspects of the product or service.

---

## 💾 Dataset

The analysis was performed on a dataset of customer reviews.

* **Source:** *(Describe where you got the data - e.g., "Scraped from [Website Name]", "Downloaded from Kaggle [Link]", "Provided CSV file 'reviews_ejemplo.csv'")*
* **Content:** The dataset primarily contains the raw text of customer reviews (`review_text` column). *(Mention other relevant columns if applicable, like ratings)*

---

## 🛠️ Methodology

The project follows a standard NLP pipeline:

1. **Data Loading:** Importing the review data using `pandas`.
2. **Text Preprocessing:** Cleaning and preparing the raw review text for analysis.
3. **Sentiment Analysis:** Applying the VADER algorithm to classify each review's sentiment.
4. **Feature Extraction:** Converting the cleaned text into a numerical format using TF-IDF Vectorization.
5. **Topic Modeling:** Using Non-negative Matrix Factorization (NMF) to identify latent topics within the reviews.
6. **Visualization:** Creating plots for sentiment distribution and word clouds for identified topics.

---

## ✨ Text Preprocessing

Raw text data is often noisy. The following steps were applied to clean the `review_text` column before topic modeling:

1. **Lowercasing:** Converting all text to lowercase.
2. **Removing Numbers and Punctuation:** Using regular expressions (`re`) to eliminate digits and punctuation marks.
3. **Removing Extra Whitespace:** Standardizing spaces.
4. **Tokenization:** Splitting sentences into individual words (tokens).
5. **Stopword Removal:** Removing common words (e.g., "el", "la", "is", "the", "and") using `nltk`'s predefined lists for Spanish and English.
6. **Lemmatization:** Reducing words to their base or dictionary form (e.g., "running" -> "run", "corriendo" -> "correr") using `nltk.stem.WordNetLemmatizer`. This helps group related words.

---

## 😊 Sentiment Analysis

Sentiment analysis aims to determine the emotional tone behind a piece of text.

**Method Used:** VADER (Valence Aware Dictionary and sEntiment Reasoner)

* **Why VADER?** It's specifically attuned to sentiments expressed in social media and review contexts, handling negations, intensity modifiers (like "very"), and capitalization effectively. It doesn't require pre-training on the specific dataset.
* **Output:** VADER provides scores for positive, negative, and neutral sentiment, along with a **compound score** ranging from -1 (most negative) to +1 (most positive).
* **Classification:** The sentiment was categorized based on the compound score:
  * **Positive:** `compound >= 0.05`
  * **Neutral:** `-0.05 < compound < 0.05`
  * **Negative:** `compound <= -0.05`

**Sentiment Distribution:**

![Sentiment Distribution](sentiment_distribution.png)
*Figure 1: Overall sentiment distribution across the reviews.*
*(Note: VADER's accuracy can be lower for languages other than English without specific tuning or a multilingual lexicon.)*

---

## 🏷️ Topic Modeling

Topic modeling is an unsupervised technique used to discover abstract "topics" that occur in a collection of documents.

**Methods Used:**

1. **TF-IDF Vectorization (`TfidfVectorizer`):**

   * Transforms the cleaned text data into a matrix where each row represents a review and each column represents a unique word.
   * The value in each cell $(d, t)$ is the **Term Frequency-Inverse Document Frequency** score of term $t$ in document $d$.
   * TF-IDF weighs words based on how frequently they appear in a document relative to how frequently they appear across all documents. Common words get lower scores, while distinctive words get higher scores.
     $$
     ext{tfidf}(t, d, D) = \text{tf}(t, d) \times \text{idf}(t, D)
     $$

     Where $\text{tf}(t, d)$ is the term frequency of term $t$ in document $d$, and $\text{idf}(t, D)$ is the inverse document frequency of term $t$ across the corpus $D$.
2. **Non-negative Matrix Factorization (NMF):**

   * An algorithm used for dimensionality reduction and topic modeling. It factorizes the TF-IDF matrix ($V$) into two lower-rank non-negative matrices: $W$ (document-topic matrix) and $H$ (topic-term matrix).
     $$
     \approx WH
     $$
   * The number of topics ($k$) is specified beforehand (in this project, $k=5$, adjusted automatically for small datasets).
   * Each row in $H$ represents a topic, and the values indicate the association strength of each word (term) with that topic.

**Identified Topics:**

The top words associated with each discovered topic provide insight into the themes discussed:

*(Note: The actual topics will vary based on your data. Manually interpret and optionally name each topic based on its top words.)*

**Topic 1:** *(Example: Product Quality/Functionality)*
![Topic 1 Word Cloud](topic_1_wordcloud.png)
*Figure 2: Word cloud for Topic 1.*

**Topic 2:** *(Example: Shipping/Delivery Experience)*
![Topic 2 Word Cloud](topic_2_wordcloud.png)
*Figure 3: Word cloud for Topic 2.*

**Topic 3:** *(Example: Price/Value)*
![Topic 3 Word Cloud](topic_3_wordcloud.png)
*Figure 4: Word cloud for Topic 3.*

**Topic 4:** *(Example: Customer Service)*
![Topic 4 Word Cloud](topic_4_wordcloud.png)
*Figure 5: Word cloud for Topic 4.*

**Topic 5:** *(Example: Specific Feature / Battery)*
![Topic 5 Word Cloud](topic_5_wordcloud.png)
*Figure 6: Word cloud for Topic 5.*

*(Adjust the number of topics and images based on your `num_topics` setting)*

---

## 📊 Results

* **Overall Sentiment:** The sentiment analysis revealed that *[Summarize the distribution, e.g., "the majority of reviews were Positive (X%), followed by Negative (Y%) and Neutral (Z%)"].*
* **Key Topics:** The topic modeling identified several distinct themes:
  * Topic 1 focused on *[Describe Topic 1 based on words, e.g., aspects related to product performance and arrival condition]*.
  * Topic 2 highlighted *[Describe Topic 2, e.g., issues concerning defects or poor quality]*.
  * Topic 3 related to *[Describe Topic 3, e.g., comments about price, value, and affordability]*.
  * *[Continue describing each topic found]*
* **Insights:** Combining sentiment and topics could reveal specific pain points (e.g., negative sentiment associated with the "shipping" topic) or strengths (e.g., positive sentiment linked to "customer service"). *(Add specific insights if you analyzed sentiment per topic)*

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YourUsername/YourRepoName.git](https://github.com/YourUsername/YourRepoName.git)
   cd YourRepoName
   ```
2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. **Install dependencies:**
   ```bash
   pip install pandas nltk vaderSentiment scikit-learn matplotlib seaborn wordcloud
   ```
4. **Prepare Data:** Place your review data in a CSV file named `reviews_ejemplo.csv` in the root directory. Ensure it has a column named `texto_reseña`. (Alternatively, modify the script to load data differently).
5. **Run the script:**
   ```bash
   python main.py  # Or your script's filename
   ```
6. **NLTK Data:** The first time you run, the script will attempt to download necessary NLTK data packages (`wordnet`, `stopwords`, `omw-1.4`). If this fails due to network errors (like 429), you may need to download them manually via the Python interpreter:
   ```python
   import nltk
   nltk.download('wordnet')
   nltk.download('stopwords')
   nltk.download('omw-1.4')
   ```
7. **Outputs:** The script prints the sentiment distribution and topics to the console. It saves `sentiment_distribution.png` and `topic_X_wordcloud.png` images.

---

## 💻 Tools Used

* **Python 3.x**
* **Pandas:** Data manipulation and loading.
* **NLTK:** Text preprocessing (tokenization, stopwords, lemmatization).
* **VADER Sentiment:** Rule-based sentiment analysis engine.
* **Scikit-learn:** TF-IDF vectorization and NMF modeling.
* **Matplotlib & Seaborn:** Data visualization (sentiment distribution).
* **WordCloud:** Visualization of topic keywords.

---

## ✅ Conclusion

This project demonstrates a practical workflow for extracting valuable insights from unstructured text data like customer reviews. Sentiment analysis provides a high-level overview of customer satisfaction, while topic modeling pinpoints the specific areas driving those sentiments.

**Future Enhancements:**

* Use a language-specific sentiment analysis tool for better accuracy if reviews are not in English.
* Experiment with LDA (Latent Dirichlet Allocation) as an alternative topic modeling algorithm.
* Perform hyperparameter tuning for TF-IDF and NMF/LDA (e.g., number of topics, `min_df`, `max_df`).
* Analyze sentiment *per topic* to correlate themes with positive/negative feedback.
* Explore more advanced preprocessing (e.g., handling emojis, slang).

---
