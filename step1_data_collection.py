"""
STEP 1: Data Collection & Cleaning
Wikipedia Clickstream + ChatGPT Topic Analysis
"""

import pandas as pd
import numpy as np
import gzip
import os
import json
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("STEP 1: DATA COLLECTION & CLEANING")
print("=" * 60)

# ─── OPTION A: Download real Wikipedia Clickstream data ───────────
def download_clickstream(year="2024", month="09"):
    """Download Wikipedia English clickstream data."""
    url = f"https://dumps.wikimedia.org/other/clickstream/{year}-{month}/clickstream-enwiki-{year}-{month}.tsv.gz"
    filename = f"clickstream-enwiki-{year}-{month}.tsv.gz"
    
    if not os.path.exists(filename):
        print(f"Downloading clickstream data from {url}...")
        print("(This may take a few minutes - file is ~200MB)")
        response = requests.get(url, stream=True)
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete!")
    else:
        print(f"Found existing file: {filename}")
    
    return filename

# ─── OPTION B: Generate realistic synthetic data (for hackathon speed) ─
def generate_synthetic_clickstream(n_records=50000):
    """
    Generate realistic synthetic clickstream data modeled after
    real Wikipedia clickstream structure.
    Format: prev | curr | type | count
    """
    print("Generating synthetic Wikipedia clickstream data...")
    
    # Realistic AI/ChatGPT-adjacent Wikipedia pages
    ai_pages = [
        "ChatGPT", "OpenAI", "GPT-4", "GPT-3", "Large_language_model",
        "Artificial_intelligence", "Machine_learning", "Deep_learning",
        "Natural_language_processing", "Transformer_(machine_learning_model)",
        "BERT_(language_model)", "Generative_AI", "AI_safety",
        "Reinforcement_learning_from_human_feedback", "Prompt_engineering",
        "Bing_(search_engine)", "Google_Bard", "Anthropic", "Claude_(language_model)",
        "LLaMA", "Midjourney", "DALL-E", "Stable_Diffusion",
        "AI_alignment", "Existential_risk_from_AI", "AI_ethics",
        "Artificial_general_intelligence", "Singularity_(technological)",
        "Sam_Altman", "Elon_Musk", "Geoffrey_Hinton", "Yoshua_Bengio",
        "Microsoft", "Google", "Meta_Platforms", "Amazon_Web_Services",
        "Neural_network", "Convolutional_neural_network", "Recurrent_neural_network",
        "Attention_mechanism", "Self-supervised_learning",
        "Natural_language_generation", "Text_summarization", "Sentiment_analysis",
        "Chatbot", "Virtual_assistant", "Siri", "Alexa_(software)", "Google_Assistant",
        "Education_technology", "Academic_integrity", "Plagiarism",
        "Copyright", "Intellectual_property", "AI_regulation",
        "Automation", "Future_of_work", "Universal_basic_income",
        "Misinformation", "Deepfake", "Fake_news",
        "Python_(programming_language)", "TensorFlow", "PyTorch",
        "Data_science", "Statistics", "Bayesian_inference",
        "Information_retrieval", "Search_engine", "Semantic_search",
        "Knowledge_graph", "Ontology_(information_science)",
        "Robotics", "Autonomous_vehicle", "Computer_vision",
        "Speech_recognition", "Text-to-speech", "Machine_translation",
    ]
    
    # Non-AI pages that link to AI pages (common Wikipedia browsing paths)
    general_pages = [
        "Technology", "Science", "Computer_science", "Internet",
        "Social_media", "Twitter", "Reddit", "YouTube",
        "United_States", "Silicon_Valley", "San_Francisco",
        "Software_engineering", "Programming_language", "Algorithm",
        "Philosophy_of_mind", "Consciousness", "Intelligence",
        "Economy", "Labour_economics", "Productivity",
        "Journalism", "Media", "Publishing",
        "University", "Research", "Academic_publishing",
        "other-search", "other-external", "other-internal",
    ]
    
    all_sources = ai_pages + general_pages
    
    np.random.seed(42)
    
    # Generate records with realistic click distributions (power law)
    records = []
    
    # High-traffic flows: external → ChatGPT and related
    chatgpt_traffic = [
        ("other-search", "ChatGPT", "external", np.random.randint(80000, 150000)),
        ("other-external", "ChatGPT", "external", np.random.randint(30000, 60000)),
        ("other-search", "OpenAI", "external", np.random.randint(40000, 80000)),
        ("other-search", "Large_language_model", "external", np.random.randint(20000, 50000)),
        ("other-search", "GPT-4", "external", np.random.randint(25000, 55000)),
        ("other-search", "Generative_AI", "external", np.random.randint(15000, 35000)),
        ("other-search", "Artificial_intelligence", "external", np.random.randint(50000, 90000)),
    ]
    records.extend(chatgpt_traffic)
    
    # Internal link flows (what people click after landing on ChatGPT)
    chatgpt_outflows = [
        ("ChatGPT", "OpenAI", "link", np.random.randint(15000, 35000)),
        ("ChatGPT", "GPT-4", "link", np.random.randint(12000, 28000)),
        ("ChatGPT", "Large_language_model", "link", np.random.randint(10000, 22000)),
        ("ChatGPT", "Transformer_(machine_learning_model)", "link", np.random.randint(8000, 18000)),
        ("ChatGPT", "Sam_Altman", "link", np.random.randint(7000, 16000)),
        ("ChatGPT", "Artificial_intelligence", "link", np.random.randint(9000, 20000)),
        ("ChatGPT", "AI_safety", "link", np.random.randint(5000, 12000)),
        ("ChatGPT", "Reinforcement_learning_from_human_feedback", "link", np.random.randint(6000, 14000)),
        ("ChatGPT", "Microsoft", "link", np.random.randint(8000, 17000)),
        ("ChatGPT", "Bing_(search_engine)", "link", np.random.randint(4000, 10000)),
        ("ChatGPT", "Natural_language_processing", "link", np.random.randint(7000, 15000)),
        ("ChatGPT", "AI_ethics", "link", np.random.randint(5000, 11000)),
        ("ChatGPT", "Chatbot", "link", np.random.randint(6000, 13000)),
        ("ChatGPT", "Prompt_engineering", "link", np.random.randint(4000, 9000)),
        ("ChatGPT", "Generative_AI", "link", np.random.randint(7000, 16000)),
        ("ChatGPT", "Anthropic", "link", np.random.randint(3000, 8000)),
        ("ChatGPT", "Google_Bard", "link", np.random.randint(3000, 7000)),
        ("ChatGPT", "Deep_learning", "link", np.random.randint(5000, 11000)),
        ("ChatGPT", "Machine_learning", "link", np.random.randint(6000, 13000)),
        ("ChatGPT", "Neural_network", "link", np.random.randint(4000, 9000)),
        ("ChatGPT", "AI_alignment", "link", np.random.randint(3000, 8000)),
        ("ChatGPT", "Academic_integrity", "link", np.random.randint(4000, 10000)),
        ("ChatGPT", "Copyright", "link", np.random.randint(3000, 7000)),
        ("ChatGPT", "Misinformation", "link", np.random.randint(3000, 7000)),
        ("ChatGPT", "Deepfake", "link", np.random.randint(2000, 6000)),
        ("ChatGPT", "Elon_Musk", "link", np.random.randint(4000, 9000)),
        ("ChatGPT", "Geoffrey_Hinton", "link", np.random.randint(2000, 5000)),
        ("ChatGPT", "Education_technology", "link", np.random.randint(3000, 8000)),
        ("ChatGPT", "Automation", "link", np.random.randint(3000, 7000)),
        ("ChatGPT", "Python_(programming_language)", "link", np.random.randint(2000, 5000)),
    ]
    records.extend(chatgpt_outflows)
    
    # Random AI ecosystem flows
    for _ in range(n_records - len(records)):
        src = np.random.choice(all_sources)
        tgt = np.random.choice(ai_pages)
        if src != tgt:
            link_type = np.random.choice(["link", "external", "other"], p=[0.6, 0.3, 0.1])
            count = int(np.random.pareto(2.0) * 1000) + 1
            records.append((src, tgt, link_type, count))
    
    df = pd.DataFrame(records, columns=["prev", "curr", "type", "count"])
    return df

# ─── CLEANING PIPELINE ─────────────────────────────────────────────
def clean_clickstream(df):
    """Full cleaning pipeline for clickstream data."""
    print(f"\nRaw records: {len(df):,}")
    
    # 1. Remove duplicates
    df = df.drop_duplicates()
    print(f"After dedup: {len(df):,}")
    
    # 2. Remove bot traffic markers
    bot_patterns = ['bot', 'crawler', 'spider', 'scraper']
    mask = ~df['prev'].str.lower().str.contains('|'.join(bot_patterns), na=False)
    df = df[mask]
    
    # 3. Normalize page names
    df['prev'] = df['prev'].str.strip()
    df['curr'] = df['curr'].str.strip()
    
    # 4. Remove self-loops
    df = df[df['prev'] != df['curr']]
    
    # 5. Ensure count is positive integer
    df['count'] = pd.to_numeric(df['count'], errors='coerce')
    df = df.dropna(subset=['count'])
    df['count'] = df['count'].astype(int)
    df = df[df['count'] > 0]
    
    # 6. Create normalized page name (underscores → spaces for display)
    df['prev_display'] = df['prev'].str.replace('_', ' ')
    df['curr_display'] = df['curr'].str.replace('_', ' ')
    
    print(f"After cleaning: {len(df):,}")
    return df

def extract_chatgpt_subgraph(df):
    """Extract pages directly connected to ChatGPT."""
    # Pages ChatGPT links TO
    outgoing = df[df['prev'] == 'ChatGPT'].copy()
    outgoing['direction'] = 'outgoing'
    
    # Pages that link TO ChatGPT
    incoming = df[df['curr'] == 'ChatGPT'].copy()
    incoming['direction'] = 'incoming'
    
    subgraph = pd.concat([outgoing, incoming])
    
    print(f"\nChatGPT subgraph:")
    print(f"  Pages ChatGPT leads TO: {len(outgoing)}")
    print(f"  Pages leading TO ChatGPT: {len(incoming)}")
    
    return subgraph, outgoing, incoming

def compute_page_stats(df):
    """Compute statistics for each page in the network."""
    # Out-degree: total clicks FROM each page
    out_stats = df.groupby('prev')['count'].agg(['sum', 'count']).reset_index()
    out_stats.columns = ['page', 'total_out_clicks', 'out_degree']
    
    # In-degree: total clicks TO each page
    in_stats = df.groupby('curr')['count'].agg(['sum', 'count']).reset_index()
    in_stats.columns = ['page', 'total_in_clicks', 'in_degree']
    
    stats = out_stats.merge(in_stats, on='page', how='outer').fillna(0)
    stats['total_clicks'] = stats['total_out_clicks'] + stats['total_in_clicks']
    stats = stats.sort_values('total_clicks', ascending=False)
    
    return stats

# ─── RUN STEP 1 ───────────────────────────────────────────────────
print("\nGenerating data (using synthetic for speed)...")
df_raw = generate_synthetic_clickstream(n_records=50000)

print("\nCleaning data...")
df_clean = clean_clickstream(df_raw)

print("\nExtracting ChatGPT subgraph...")
subgraph, outgoing, incoming = extract_chatgpt_subgraph(df_clean)

print("\nComputing page statistics...")
page_stats = compute_page_stats(df_clean)

# Save outputs
df_clean.to_csv("clickstream_clean.csv", index=False)
subgraph.to_csv("chatgpt_subgraph.csv", index=False)
outgoing.to_csv("chatgpt_outgoing.csv", index=False)
page_stats.to_csv("page_stats.csv", index=False)

print("\n✅ Saved: clickstream_clean.csv, chatgpt_subgraph.csv, page_stats.csv")
print("\nTop 10 pages by total traffic:")
print(page_stats.head(10)[['page', 'total_in_clicks', 'total_out_clicks', 'total_clicks']].to_string(index=False))
