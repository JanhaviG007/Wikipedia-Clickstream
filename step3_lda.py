"""
STEP 3: LDA Topic Modelling + Custom Coherence Score
Discovers latent topics in ChatGPT-adjacent Wikipedia articles
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("STEP 3: LDA TOPIC MODELLING")
print("=" * 60)

# ─── RE-USE CORPUS FROM STEP 2 ────────────────────────────────────
# Import corpus directly (avoids file dependency for hackathon)
from step2_tfidf import ARTICLE_CORPUS, preprocess_text

# ─── LDA SETUP ────────────────────────────────────────────────────
N_TOPICS = 7
TOP_WORDS = 10
RANDOM_STATE = 42

pages = list(ARTICLE_CORPUS.keys())
texts = [preprocess_text(ARTICLE_CORPUS[p]) for p in pages]

# Use CountVectorizer (LDA needs raw counts, not TF-IDF)
count_vectorizer = CountVectorizer(
    max_features=300,
    stop_words='english',
    ngram_range=(1, 1),
    min_df=1,
    max_df=0.95
)

count_matrix = count_vectorizer.fit_transform(texts)
vocab = count_vectorizer.get_feature_names_out()

print(f"\nCount matrix: {count_matrix.shape}")
print(f"Vocabulary: {len(vocab)} terms")

# ─── FIT LDA ──────────────────────────────────────────────────────
print(f"\nFitting LDA with {N_TOPICS} topics...")
lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    max_iter=100,
    learning_method='online',
    random_state=RANDOM_STATE,
    doc_topic_prior=0.1,     # sparse document-topic distribution
    topic_word_prior=0.01,   # sparse topic-word distribution
)
doc_topic_matrix = lda.fit_transform(count_matrix)

print(f"LDA perplexity (lower=better): {lda.perplexity(count_matrix):.2f}")

# ─── EXTRACT TOP WORDS PER TOPIC ──────────────────────────────────
def get_topic_words(lda_model, vocab, top_n=10):
    """Extract top words for each topic."""
    topics = {}
    for topic_idx, topic in enumerate(lda_model.components_):
        top_word_indices = topic.argsort()[::-1][:top_n]
        words = [(vocab[i], float(topic[i])) for i in top_word_indices]
        topics[topic_idx] = words
    return topics

topic_words = get_topic_words(lda, vocab, top_n=TOP_WORDS)

# ─── TOPIC LABELLING ──────────────────────────────────────────────
# Manually assign meaningful labels based on top words
TOPIC_LABELS = {
    0: "AI Ethics & Society",
    1: "Language Models & Architecture",
    2: "Research & Academia",
    3: "Industry & Products",
    4: "Policy & Regulation",
    5: "Education & Applications",
    6: "Safety & Alignment",
}

# Auto-assign labels based on keyword inspection
def auto_label_topic(words_scores, labels_map):
    """Try to find best label from keyword inspection."""
    keywords = [w for w, s in words_scores[:5]]
    keyword_str = " ".join(keywords)
    return keyword_str  # Return as fallback

# ─── CUSTOM COHERENCE SCORE ───────────────────────────────────────
def compute_coherence_score(topic_words_dict, count_matrix, vocab_list):
    """
    Custom Coherence Score using pairwise PMI-inspired cosine similarity.
    
    For each topic:
      1. Get top-N word vectors from the co-occurrence matrix
      2. Compute pairwise cosine similarity between word vectors
      3. Average the upper triangle (excluding diagonal)
    
    Higher score = more coherent topic (words co-occur in similar contexts)
    
    This approximates NPMI coherence without requiring external reference corpus.
    """
    vocab_list = list(vocab_list)
    # Convert count matrix to word co-occurrence proxy
    # Each word's "vector" = its distribution across documents
    word_doc_matrix = count_matrix.T.toarray()  # shape: (vocab, docs)
    
    coherence_scores = {}
    
    for topic_idx, words_scores in topic_words_dict.items():
        word_list = [w for w, s in words_scores]
        
        # Get indices of topic words in vocabulary
        indices = []
        for w in word_list:
            if w in vocab_list:
                indices.append(vocab_list.index(w))
        
        if len(indices) < 2:
            coherence_scores[topic_idx] = 0.0
            continue
        
        # Get document distribution vectors for each word
        word_vectors = word_doc_matrix[indices]  # shape: (n_words, n_docs)
        
        # Add small epsilon to avoid zero vectors
        word_vectors = word_vectors + 1e-8
        
        # Normalize vectors
        norms = np.linalg.norm(word_vectors, axis=1, keepdims=True)
        word_vectors_norm = word_vectors / norms
        
        # Pairwise cosine similarity
        sim_matrix = np.dot(word_vectors_norm, word_vectors_norm.T)
        
        # Average upper triangle (excluding diagonal)
        n = len(indices)
        upper_tri = sim_matrix[np.triu_indices(n, k=1)]
        score = float(upper_tri.mean())
        
        coherence_scores[topic_idx] = score
    
    return coherence_scores

print("\nComputing custom coherence scores...")
coherence_scores = compute_coherence_score(topic_words, count_matrix, vocab)

# ─── ASSIGN DOCUMENTS TO TOPICS ───────────────────────────────────
def assign_doc_topics(doc_topic_matrix, pages, threshold=0.1):
    """Assign each document its dominant topic."""
    assignments = []
    for i, page in enumerate(pages):
        topic_dist = doc_topic_matrix[i]
        dominant_topic = topic_dist.argmax()
        dominant_prob = topic_dist.max()
        
        # Secondary topic (second highest probability)
        sorted_topics = topic_dist.argsort()[::-1]
        secondary_topic = sorted_topics[1] if len(sorted_topics) > 1 else dominant_topic
        secondary_prob = topic_dist[secondary_topic]
        
        assignments.append({
            'page': page,
            'page_display': page.replace('_', ' '),
            'dominant_topic': int(dominant_topic),
            'dominant_topic_label': TOPIC_LABELS.get(dominant_topic, f"Topic {dominant_topic}"),
            'dominant_prob': float(dominant_prob),
            'secondary_topic': int(secondary_topic),
            'secondary_prob': float(secondary_prob),
            **{f'topic_{j}_prob': float(doc_topic_matrix[i][j]) for j in range(doc_topic_matrix.shape[1])}
        })
    
    return pd.DataFrame(assignments)

doc_assignments = assign_doc_topics(doc_topic_matrix, pages)

# ─── PRINT RESULTS ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TOPIC MODELLING RESULTS")
print("=" * 60)

for topic_idx, words_scores in topic_words.items():
    label = TOPIC_LABELS.get(topic_idx, f"Topic {topic_idx}")
    coherence = coherence_scores.get(topic_idx, 0)
    words_str = ", ".join([w for w, s in words_scores[:8]])
    print(f"\nTopic {topic_idx}: {label}")
    print(f"  Coherence: {coherence:.4f}")
    print(f"  Words: {words_str}")
    
    # Show articles assigned to this topic
    topic_pages = doc_assignments[doc_assignments['dominant_topic'] == topic_idx]['page_display'].tolist()
    print(f"  Articles: {', '.join(topic_pages[:5])}")

print(f"\nMean Coherence Score: {np.mean(list(coherence_scores.values())):.4f}")

# ─── SAVE OUTPUTS ─────────────────────────────────────────────────
doc_assignments.to_csv("doc_topic_assignments.csv", index=False)

# Save topic words with labels
topic_summary = []
for topic_idx, words_scores in topic_words.items():
    topic_summary.append({
        'topic_id': topic_idx,
        'label': TOPIC_LABELS.get(topic_idx, f"Topic {topic_idx}"),
        'coherence': coherence_scores.get(topic_idx, 0),
        'top_words': [w for w, s in words_scores],
        'top_scores': [s for w, s in words_scores]
    })

with open("topic_summary.json", "w") as f:
    json.dump(topic_summary, f, indent=2)

# Save doc-topic matrix
np.save("doc_topic_matrix.npy", doc_topic_matrix)

print("\n✅ Saved: doc_topic_assignments.csv, topic_summary.json, doc_topic_matrix.npy")
