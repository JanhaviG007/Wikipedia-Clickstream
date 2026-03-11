"""
STEP 2: TF-IDF Text Feature Extraction
Wikipedia article text → keyword features per topic page
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import json
import re
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("STEP 2: TF-IDF TEXT FEATURE EXTRACTION")
print("=" * 60)

# ─── WIKIPEDIA ARTICLE CORPUS ─────────────────────────────────────
# We use pre-defined article summaries to avoid network dependency.
# In a real project: use `wikipedia` library or Wikipedia API dumps.

ARTICLE_CORPUS = {
    "ChatGPT": """ChatGPT is an AI-powered chatbot developed by OpenAI, launched in November 2022. 
    It is built on large language models from the GPT series. ChatGPT uses reinforcement learning 
    from human feedback (RLHF) to align responses with human preferences. The model can engage in 
    conversational dialogue, answer questions, write code, create essays, and assist with many 
    language tasks. ChatGPT rapidly gained over 100 million users within two months of launch. 
    It raised significant concerns about academic integrity, misinformation, copyright, and job 
    displacement. The model demonstrated impressive capabilities in natural language understanding 
    and generation. OpenAI offers both free and premium subscription tiers for ChatGPT access.""",

    "OpenAI": """OpenAI is an American artificial intelligence research laboratory founded in 2015. 
    It conducts research on artificial intelligence with the declared intention of promoting and 
    developing friendly AI. OpenAI developed GPT series models, DALL-E image generation, and 
    the Codex programming assistant. The company transitioned from a non-profit to a capped-profit 
    structure. Microsoft invested billions of dollars in OpenAI and integrated its models into 
    products including Bing search engine and Office 365. Sam Altman serves as CEO. OpenAI 
    focuses on AI safety research alongside capability development.""",

    "Large_language_model": """A large language model (LLM) is a type of language model notable 
    for its ability to achieve general-purpose language generation and understanding. LLMs are 
    trained on massive text datasets using self-supervised learning. They use transformer 
    architectures with attention mechanisms. Examples include GPT-4, Claude, LLaMA, and PaLM. 
    LLMs demonstrate emergent capabilities at scale including reasoning, summarization, translation, 
    and code generation. They are evaluated using benchmarks like MMLU, HellaSwag, and HumanEval. 
    Fine-tuning and prompt engineering customize LLMs for specific tasks.""",

    "Transformer_(machine_learning_model)": """The transformer is a deep learning architecture 
    introduced in 2017 in the paper Attention Is All You Need. It relies entirely on attention 
    mechanisms to draw global dependencies between input and output. Transformers have largely 
    replaced recurrent neural networks for NLP tasks. The encoder processes input sequences while 
    the decoder generates output. Multi-head attention allows the model to attend to different 
    positions simultaneously. Positional encodings preserve word order information. BERT uses 
    encoder-only transformers while GPT uses decoder-only architecture.""",

    "AI_safety": """AI safety is a research area focused on ensuring that artificial intelligence 
    systems behave as intended and remain beneficial. Key concerns include alignment of AI goals 
    with human values, interpretability of model decisions, robustness to distribution shift, 
    and prevention of harmful outputs. Researchers study reward hacking, specification gaming, 
    and goal misgeneralization. Organizations like Anthropic, DeepMind, and the Center for Human 
    Compatible AI work on safety research. RLHF and constitutional AI are alignment techniques. 
    Existential risk from superintelligent AI is a controversial but studied concern.""",

    "Reinforcement_learning_from_human_feedback": """Reinforcement learning from human feedback 
    (RLHF) is a technique to train AI systems using human preferences as reward signal. A reward 
    model is trained on human comparisons between model outputs. The language model is then 
    fine-tuned using proximal policy optimization to maximize predicted reward. RLHF helps align 
    model behavior with human values, reducing harmful outputs. ChatGPT and Claude use RLHF. 
    Challenges include reward hacking and the difficulty of capturing complex human preferences. 
    Constitutional AI extends RLHF with AI-generated feedback.""",

    "Artificial_intelligence": """Artificial intelligence is intelligence demonstrated by machines, 
    as opposed to natural intelligence displayed by animals and humans. AI research covers machine 
    learning, knowledge representation, planning, natural language processing, and robotics. 
    Modern AI is dominated by deep learning approaches using neural networks. Applications span 
    computer vision, speech recognition, autonomous driving, medical diagnosis, and game playing. 
    AI winter periods followed early hype cycles. The current AI boom is driven by large datasets, 
    computational power, and algorithmic advances. Ethical concerns include bias, privacy, 
    unemployment, and autonomous weapons.""",

    "Machine_learning": """Machine learning is a branch of artificial intelligence that gives 
    computers the ability to learn from data without being explicitly programmed. Supervised 
    learning uses labeled examples, unsupervised learning finds patterns in unlabeled data, and 
    reinforcement learning learns through reward signals. Key algorithms include decision trees, 
    support vector machines, neural networks, and gradient boosting. Overfitting and underfitting 
    are core challenges. Regularization, cross-validation, and ensemble methods improve 
    generalization. Feature engineering extracts informative representations from raw data.""",

    "Deep_learning": """Deep learning uses multi-layer neural networks to learn hierarchical 
    representations from data. Convolutional networks excel at image recognition. Recurrent 
    networks model sequential data. Transformers have transformed natural language processing. 
    Generative adversarial networks produce realistic synthetic data. Backpropagation and 
    gradient descent optimize network weights. GPUs and TPUs accelerate training. Deep learning 
    achieved superhuman performance on image classification, speech recognition, and game playing. 
    Challenges include interpretability, data requirements, and computational cost.""",

    "Natural_language_processing": """Natural language processing (NLP) is a subfield of AI 
    concerned with computer understanding and generation of human language. Tasks include 
    sentiment analysis, named entity recognition, machine translation, question answering, 
    and text summarization. Statistical approaches gave way to neural methods. Word embeddings 
    like Word2Vec and GloVe represent words as dense vectors. Pre-trained transformers like BERT 
    and GPT revolutionized NLP through transfer learning. Evaluation metrics include BLEU for 
    translation, ROUGE for summarization, and F1 for classification.""",

    "Prompt_engineering": """Prompt engineering is the practice of designing input prompts to 
    optimize outputs from large language models. Techniques include zero-shot prompting, few-shot 
    examples, chain-of-thought reasoning, role specification, and output format instructions. 
    Well-crafted prompts improve accuracy, reduce hallucinations, and guide model behavior. 
    System prompts establish context and constraints. Prompt injection attacks exploit model 
    instruction following. Automated prompt optimization searches for effective prompts 
    programmatically. The field emerged as LLMs became widely deployed.""",

    "AI_ethics": """AI ethics addresses moral issues raised by artificial intelligence systems. 
    Key concerns include algorithmic bias and discrimination, privacy violations from data 
    collection, lack of transparency in black-box models, accountability for AI decisions, 
    and the impact of automation on employment. Fairness metrics quantify disparate impact 
    across demographic groups. Explainable AI techniques make model decisions interpretable. 
    Regulatory frameworks like the EU AI Act classify AI systems by risk level. Professional 
    codes of conduct guide responsible AI development. Diverse development teams help identify 
    potential harms.""",

    "Generative_AI": """Generative AI refers to artificial intelligence systems that can create 
    new content including text, images, audio, video, and code. Large language models generate 
    coherent text. Diffusion models create photorealistic images. Generative adversarial networks 
    produce synthetic data. Applications include creative writing assistance, image generation, 
    music composition, video synthesis, and drug discovery. Concerns include deepfakes, 
    intellectual property violations, and AI-generated misinformation. The generative AI market 
    grew explosively after ChatGPT demonstrated capability to mass audiences.""",

    "Academic_integrity": """Academic integrity refers to ethical standards in education including 
    honesty, fairness, and responsibility. Traditional violations include plagiarism, cheating, 
    and fabrication. AI tools like ChatGPT created new challenges for academic integrity as 
    students can generate essays and solutions automatically. Institutions developed AI detection 
    tools and updated honor codes. Some educators embraced AI as a learning tool while others 
    banned it. The debate raised questions about assessment design, skill development, and the 
    purpose of education. Contract cheating services predated AI but became more accessible.""",

    "Misinformation": """Misinformation is false or inaccurate information spread regardless of 
    intent. Disinformation involves deliberately false information. Social media platforms 
    accelerate viral spread of false claims. AI language models can hallucinate facts and 
    generate convincing false content at scale. Deepfakes create manipulated video and audio. 
    Fact-checking organizations verify claims and label false content. Platform moderation 
    attempts to reduce harmful misinformation. Media literacy education helps audiences 
    evaluate source credibility. Election integrity is particularly vulnerable to coordinated 
    disinformation campaigns.""",

    "Chatbot": """A chatbot is a software application that simulates human conversation through 
    text or voice interaction. Rule-based chatbots follow scripted decision trees. AI chatbots 
    use natural language processing to understand intent and generate responses. Early chatbots 
    like ELIZA used pattern matching. Modern chatbots leverage transformer models. Applications 
    include customer service, virtual assistants, mental health support, and education. 
    Chatbots face challenges with context maintenance, sarcasm, and edge cases. The Turing 
    test evaluates machine conversational ability. Voice interfaces extend chatbots to audio.""",

    "Sam_Altman": """Sam Altman is an American entrepreneur and CEO of OpenAI. He previously 
    served as president of Y Combinator, a leading startup accelerator. Altman led OpenAI through 
    the development and release of GPT series models and ChatGPT. He advocates for AI safety 
    while simultaneously accelerating AI development. In November 2023, the OpenAI board briefly 
    fired Altman before reinstating him following employee backlash. He testified before the US 
    Senate on AI regulation. Altman has discussed potential risks of artificial general 
    intelligence and the need for international governance frameworks.""",

    "AI_regulation": """AI regulation refers to government oversight and legal frameworks 
    governing artificial intelligence development and deployment. The European Union AI Act 
    classifies AI systems by risk and imposes requirements for high-risk applications. The United 
    States issued executive orders on AI safety and published voluntary commitments from AI 
    companies. China implemented regulations on generative AI services. Debates center on 
    innovation versus safety, liability for AI harms, mandatory testing requirements, and 
    transparency obligations. International coordination faces challenges from geopolitical 
    competition in AI development.""",

    "Education_technology": """Education technology encompasses digital tools and platforms 
    for learning. Learning management systems organize course content and track progress. 
    Intelligent tutoring systems adapt to individual student needs. AI tools assist with 
    personalized learning paths, automated grading, and administrative tasks. ChatGPT disrupted 
    education by enabling students to generate written assignments automatically. Schools 
    developed new assessment strategies and AI literacy curricula. Online learning platforms 
    expanded access to education globally. EdTech investment grew substantially during the 
    COVID-19 pandemic.""",

    "Copyright": """Copyright is a legal right that grants creators exclusive control over 
    original works. AI-generated content raised questions about authorship and ownership. 
    Training data for AI models may include copyrighted text and images without explicit 
    permission. Class action lawsuits targeted AI companies for scraping copyrighted material. 
    The US Copyright Office ruled that purely AI-generated works cannot be copyrighted. 
    Fair use doctrine may permit some AI training on copyrighted data. International copyright 
    frameworks vary significantly across jurisdictions. Licensing agreements between AI 
    companies and publishers began emerging.""",

    "Deepfake": """Deepfakes are synthetic media in which a person's likeness is replaced with 
    someone else using deep learning techniques. Generative adversarial networks create 
    convincing face swaps. Deepfakes enable non-consensual intimate imagery, political 
    manipulation, and fraud. Detection tools analyze visual artifacts and inconsistencies. 
    Platforms developed policies against harmful deepfake content. Legislation in several 
    jurisdictions criminalized non-consensual deepfake pornography. The technology also has 
    legitimate applications in film production and entertainment. Voice cloning extends 
    deepfakes to audio content.""",

    "Geoffrey_Hinton": """Geoffrey Hinton is a British-Canadian computer scientist known as 
    the godfather of deep learning. He developed backpropagation and foundational neural network 
    architectures at the University of Toronto. Hinton won the Turing Award in 2018 alongside 
    Yoshua Bengio and Yann LeCun. He worked at Google Brain from 2013 to 2023. After leaving 
    Google, Hinton publicly warned about existential risks from advanced AI systems. He expressed 
    regret about his contributions to AI development given potential dangers. Hinton advocates 
    for urgent AI safety research and international cooperation on AI governance.""",

    "Automation": """Automation refers to using technology to perform tasks with minimal human 
    intervention. Industrial automation replaced manufacturing jobs historically. Robotic process 
    automation handles repetitive digital tasks. AI automation increasingly affects knowledge 
    work including writing, coding, analysis, and customer service. Economic studies disagree 
    on net employment effects as automation eliminates some jobs while creating others. Low-wage 
    and routine-task jobs face highest displacement risk. Universal basic income proposals 
    address potential technological unemployment. Retraining programs help workers transition 
    to new roles.""",

    "Python_(programming_language)": """Python is a high-level general-purpose programming 
    language emphasizing code readability. It is the dominant language for data science, machine 
    learning, and AI research. Key libraries include NumPy for numerical computing, pandas for 
    data manipulation, scikit-learn for machine learning, TensorFlow and PyTorch for deep 
    learning. Python's simple syntax and large ecosystem make it accessible for beginners. 
    Jupyter notebooks enable interactive data exploration. Python is also widely used for 
    web development, automation, and scientific computing. The language is interpreted and 
    dynamically typed.""",

    "Elon_Musk": """Elon Musk is a technology entrepreneur who co-founded OpenAI in 2015 but 
    departed from its board in 2018. He later criticized OpenAI's direction and Microsoft 
    partnership. Musk founded xAI and developed the Grok AI assistant integrated with X 
    (formerly Twitter) which he acquired in 2022. He sued OpenAI and Sam Altman alleging 
    deviation from the original non-profit mission. Musk advocates for AI safety regulation 
    while simultaneously developing AI systems. His companies SpaceX and Tesla use AI for 
    autonomous systems and manufacturing.""",

    "Anthropic": """Anthropic is an AI safety company founded in 2021 by former OpenAI researchers 
    including Dario Amodei and Daniela Amodei. The company develops Claude, an AI assistant 
    emphasizing safety and helpfulness. Anthropic pioneered constitutional AI as an alignment 
    technique. The company received major investments from Google and Amazon. Anthropic publishes 
    AI safety research on interpretability, robustness, and alignment. Claude models compete 
    with GPT-4 across benchmarks for reasoning, coding, and instruction following. The company 
    maintains a public benefit corporation structure with a long-term benefit trust.""",

    "Neural_network": """A neural network is a computational model inspired by biological 
    neurons. Artificial neurons are organized in layers and connected with weighted edges. 
    The input layer receives data, hidden layers learn representations, and the output layer 
    produces predictions. Activation functions introduce nonlinearity. Backpropagation computes 
    gradients for weight updates. Deep networks with many layers can learn complex hierarchical 
    features. Applications span image recognition, speech processing, and natural language 
    understanding. Recurrent and convolutional architectures specialize for sequential and 
    spatial data respectively.""",

    "AI_alignment": """AI alignment is the challenge of ensuring AI systems pursue intended 
    goals and remain beneficial. Misaligned AI might optimize for proxies rather than true 
    objectives or pursue instrumental goals harmful to humans. Technical approaches include 
    reward modeling, debate, amplification, and interpretability. Value learning attempts to 
    infer human preferences from behavior. Corrigibility research ensures AI accepts correction. 
    Mesa-optimization concerns inner misalignment in learned models. Scalable oversight addresses 
    supervising AI systems more capable than humans. Paul Christiano, Stuart Russell, and Eliezer 
    Yudkowsky are prominent researchers.""",
}

def preprocess_text(text):
    """Clean and normalize article text."""
    # Lowercase
    text = text.lower()
    # Remove special characters, keep letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def build_tfidf_features(corpus_dict):
    """Build TF-IDF matrix from article corpus."""
    print(f"\nBuilding TF-IDF features for {len(corpus_dict)} articles...")
    
    pages = list(corpus_dict.keys())
    texts = [preprocess_text(corpus_dict[p]) for p in pages]
    
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words='english',
        ngram_range=(1, 2),      # unigrams and bigrams
        min_df=1,
        max_df=0.95,
        sublinear_tf=True        # apply log normalization
    )
    
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    print(f"Vocabulary size: {len(feature_names)}")
    
    return tfidf_matrix, feature_names, pages, vectorizer

def get_top_keywords(tfidf_matrix, feature_names, pages, top_n=10):
    """Get top keywords for each article."""
    results = {}
    for i, page in enumerate(pages):
        row = tfidf_matrix[i]
        if hasattr(row, 'toarray'):
            scores = row.toarray().flatten()
        else:
            scores = np.array(row).flatten()
        
        top_indices = scores.argsort()[::-1][:top_n]
        keywords = [(feature_names[j], float(scores[j])) for j in top_indices if scores[j] > 0]
        results[page] = keywords
    
    return results

def create_keyword_df(top_keywords):
    """Convert keyword dict to flat dataframe."""
    rows = []
    for page, keywords in top_keywords.items():
        for rank, (word, score) in enumerate(keywords):
            rows.append({
                'page': page,
                'page_display': page.replace('_', ' '),
                'keyword': word,
                'tfidf_score': score,
                'rank': rank + 1
            })
    return pd.DataFrame(rows)

# ─── RUN STEP 2 ───────────────────────────────────────────────────
tfidf_matrix, feature_names, pages, vectorizer = build_tfidf_features(ARTICLE_CORPUS)
top_keywords = get_top_keywords(tfidf_matrix, feature_names, pages, top_n=15)
keyword_df = create_keyword_df(top_keywords)

# Save outputs
keyword_df.to_csv("tfidf_keywords.csv", index=False)
np.save("tfidf_matrix.npy", tfidf_matrix.toarray())
np.save("feature_names.npy", feature_names)

with open("pages.json", "w") as f:
    json.dump(pages, f)

with open("top_keywords.json", "w") as f:
    json.dump(top_keywords, f)

print("\n✅ Saved: tfidf_keywords.csv, tfidf_matrix.npy, top_keywords.json")
print("\nTop keywords for ChatGPT article:")
for word, score in top_keywords.get("ChatGPT", [])[:10]:
    print(f"  {word:40s} {score:.4f}")
