import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer # Note: VADER is primarily English-focused.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings # To suppress the Seaborn warning if needed

# --- Suppress specific Seaborn FutureWarning ---
# warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn._oldcore") # Optional: uncomment to hide warning

# --- Descargar recursos de NLTK (solo la primera vez) ---
# (Corrected download handling from previous step)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Descargando recurso 'wordnet' de NLTK...")
    nltk.download('wordnet')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Descargando recurso 'stopwords' de NLTK...")
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    print("Descargando recurso 'omw-1.4' de NLTK...")
    nltk.download('omw-1.4')


print("--- Iniciando Proyecto 1: Análisis de Sentimiento y Topic Modeling ---")

# --- PASO 1: Carga de Datos (Ejemplo) ---
try:
    try:
        df = pd.read_csv('reviews_ejemplo.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv('reviews_ejemplo.csv', encoding='latin1')
        except UnicodeDecodeError:
            df = pd.read_csv('reviews_ejemplo.csv', encoding='iso-8859-1')

    if 'texto_reseña' not in df.columns:
        print("\nERROR: El CSV debe contener una columna llamada 'texto_reseña'.")
        print(f"Columnas encontradas: {list(df.columns)}")
        exit()
    print("\nDatos de ejemplo cargados.")
    df.rename(columns={'texto_reseña': 'review_text'}, inplace=True)
    df.dropna(subset=['review_text'], inplace=True)
    df['review_text'] = df['review_text'].astype(str)
    print(f"Número de reseñas después de eliminar nulos: {len(df)}")

except FileNotFoundError:
    print("\nERROR: Archivo 'reviews_ejemplo.csv' no encontrado.")
    print("Usando DataFrame de ejemplo interno...")
    data_ejemplo = {'review_text': [
        "Me encantó este producto, funciona perfectamente y llegó rápido.",
        "Muy malo, dejó de funcionar a los dos días. No lo recomiendo.",
        "Es un producto aceptable por el precio, cumple su función.",
        "La calidad no es la mejor, pero es barato. Regular.",
        "Excelente servicio al cliente y el producto superó mis expectativas.",
        "Terrible experiencia, el envío tardó semanas y el producto vino dañado.",
        "Funciona bien, aunque la batería podría durar más.",
        "Increíble calidad-precio, lo volvería a comprar sin duda."
    ]}
    df = pd.DataFrame(data_ejemplo)
    print("DataFrame de ejemplo creado con éxito.")

except Exception as e:
    print(f"Error inesperado al cargar los datos: {e}")
    exit()


# --- PASO 2: Limpieza y Preprocesamiento de Texto ---
print("\n--- 2. Preprocesando Texto ---")
lemmatizer = WordNetLemmatizer()
# Ensure stopwords are downloaded before using them
try:
    stop_words_es = set(stopwords.words('spanish'))
    stop_words_en = set(stopwords.words('english'))
    stop_words = stop_words_es.union(stop_words_en)
except LookupError:
    print("Error: Stopwords not downloaded. Please ensure NLTK downloads completed.")
    stop_words = set() # Use an empty set as fallback

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    # Check if WordNet is available before lemmatizing
    try:
        lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    except LookupError:
         print("Error: WordNet resource not found during lemmatization. Skipping lemmatization.")
         lemmatized_tokens = [word for word in tokens if word not in stop_words and len(word) > 2] # Fallback without lemmatization
    return ' '.join(lemmatized_tokens)

df['cleaned_text'] = df['review_text'].apply(preprocess_text)
df = df[df['cleaned_text'] != ""] # Remove rows that became empty after cleaning
print(f"Número de reseñas después de limpieza: {len(df)}")
if not df.empty:
    print("Texto preprocesado (primeras 5):")
    print(df['cleaned_text'].head())
else:
    print("DataFrame vacío después de la limpieza. No se puede continuar.")
    exit()

# --- PASO 3: Análisis de Sentimiento ---
print("\n--- 3. Realizando Análisis de Sentimiento con VADER ---")
# Note: VADER is primarily trained on English and may not be accurate for Spanish.
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    vs = analyzer.polarity_scores(text)
    compound_score = vs['compound']
    if compound_score >= 0.05:
        return 'Positivo'
    elif compound_score <= -0.05:
        return 'Negativo'
    else:
        return 'Neutral'

df['sentiment'] = df['review_text'].apply(get_sentiment)

# Visualizar distribución de sentimiento (Addressing the FutureWarning)
plt.figure(figsize=(8, 5))
# Assign 'sentiment' to hue and disable legend for the new Seaborn behavior
sns.countplot(data=df, x='sentiment', order=['Positivo', 'Neutral', 'Negativo'],
              palette='viridis', hue='sentiment', legend=False)
plt.title('Distribución de Sentimientos en las Reseñas (Usando VADER)')
plt.xlabel('Sentimiento (Nota: VADER es mejor para inglés)')
plt.ylabel('Número de Reseñas')
plt.tight_layout()
plt.savefig('sentiment_distribution.png')
print("\nGráfico de distribución de sentimientos guardado en 'sentiment_distribution.png'")
plt.clf()

print("\nDistribución de Sentimientos (Usando VADER):")
# Ensure all categories are shown, filling missing ones with 0%
sentiment_counts = df['sentiment'].value_counts(normalize=True).reindex(['Positivo', 'Neutral', 'Negativo'], fill_value=0)
print(sentiment_counts.map("{:.2%}".format))


# --- PASO 4: Topic Modeling ---
print("\n--- 4. Realizando Topic Modeling con NMF ---")

num_reviews = len(df)
num_topics = 5 # Desired number of topics

if num_reviews < num_topics:
    print(f"\nAdvertencia: Número de reseñas ({num_reviews}) es menor que el número de temas deseado ({num_topics}).")
    num_topics = max(1, num_reviews) # Reduce topics to number of reviews or 1
    print(f"Ajustando número de temas a {num_topics}.")

# Adjust min_df for very small datasets
current_min_df = 1 if num_reviews < 10 else 2
print(f"Usando min_df = {current_min_df} para TF-IDF debido al tamaño del dataset ({num_reviews} reseñas).")

vectorizer = TfidfVectorizer(max_df=0.95, min_df=current_min_df, stop_words=list(stop_words))

try:
    tfidf_matrix = vectorizer.fit_transform(df['cleaned_text'])
    feature_names = vectorizer.get_feature_names_out()
    num_features = tfidf_matrix.shape[1]

    if num_features == 0:
        print("\nNo se encontraron características (palabras únicas) después de la vectorización TF-IDF.")
        print("Esto puede ocurrir si el texto es muy corto, similar, o si se eliminaron todas las palabras.")
    else:
        print(f"Matriz TF-IDF creada con {num_reviews} documentos y {num_features} características.")

        # Further adjust num_topics if it's greater than the number of features found
        if num_topics > num_features:
            print(f"\nAdvertencia: Número de temas ({num_topics}) es mayor que el número de características encontradas ({num_features}).")
            num_topics = max(1, num_features) # Cannot have more topics than features
            print(f"Ajustando número de temas a {num_topics}.")

        if num_topics > 0:
            # Check for NNDSVDa compatibility: n_components <= min(n_samples, n_features)
            current_init = 'nndsvda'
            if num_topics > min(num_reviews, num_features):
                print(f"Cambiando inicialización de NMF a 'random' porque num_topics ({num_topics}) > min(n_samples={num_reviews}, n_features={num_features}).")
                current_init = 'random'

            nmf_model = NMF(n_components=num_topics, init=current_init, random_state=42, max_iter=300, l1_ratio=0.5, solver='cd')
            nmf_model.fit(tfidf_matrix)

            def display_topics(model, feature_names, num_top_words):
                for topic_idx, topic in enumerate(model.components_):
                    print("-" * 20)
                    print(f"Tema #{topic_idx + 1}:")
                    # Check if the topic vector is valid
                    if topic.sum() == 0 or len(topic.argsort()) == 0:
                        print("  (Tema vacío o inválido)")
                        continue
                    top_words_indices = topic.argsort()[:-num_top_words - 1:-1]
                    top_words = [feature_names[i] for i in top_words_indices if topic[i] > 1e-5] # Filter out words with near-zero weight

                    if not top_words:
                         print("  (No se encontraron palabras significativas para este tema)")
                         continue

                    print("  " + " ".join(top_words))

                    # Generate Word Cloud
                    word_freq = {feature_names[i]: topic[i] for i in top_words_indices if topic[i] > 1e-5}
                    if word_freq:
                        try:
                             wordcloud = WordCloud(stopwords=stop_words, background_color="white", width=800, height=400, max_words=50).generate_from_frequencies(word_freq)
                             plt.figure(figsize=(10,5))
                             plt.imshow(wordcloud, interpolation='bilinear')
                             plt.axis("off")
                             plt.title(f'Word Cloud Tema #{topic_idx + 1}')
                             plt.tight_layout()
                             plt.savefig(f'topic_{topic_idx + 1}_wordcloud.png')
                             plt.clf()
                        except ValueError as wc_error:
                             print(f"  (Advertencia al generar Word Cloud para Tema #{topic_idx + 1}: {wc_error})")
                    else:
                        print(f"  (No se pudo generar Word Cloud para Tema #{topic_idx + 1} - sin palabras suficientes)")


            num_top_words = 10
            print(f"\nPrincipales {num_top_words} palabras por tema:")
            display_topics(nmf_model, feature_names, num_top_words)
            print(f"\nWord Clouds para cada tema guardadas como 'topic_X_wordcloud.png' (si fue posible generarlas).")
        else:
             print("\nNo se pudo ajustar el modelo NMF: número de temas resultante es cero.")

except ValueError as ve:
    print(f"\nError durante la vectorización o el ajuste NMF: {ve}")
    print("Verifica la configuración de min_df/max_df y el contenido del texto limpio.")


# --- PASO 5: Conclusiones ---
print("\n--- 5. Análisis Completado ---")
print("Revisa los gráficos generados ('sentiment_distribution.png', 'topic_X_wordcloud.png')")
print("y los temas impresos en la consola para tus conclusiones.")
print("Recuerda las limitaciones de VADER para texto en español.")

print("\n--- Proyecto Finalizado ---")