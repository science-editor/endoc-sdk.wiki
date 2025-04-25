# Workflow 1: Summarisation and Keyword Extraction

## Step 1: Search for Papers Based on Keywords

```python
# Use chosen keywords to search for papers
doc_search_result = client.document_search(
    ranking_variable="BERT",
    keywords=["protein folding", "deep learning"] #specify keywords
)

# Here you can set how many papers you want to retrieve
paper_list = doc_search_result.response.paper_list[:10]
```

Example output:

`PaperMetadata(collection='S2AG', id_field='id_int', id_type='int', id_value='273098644')`

## Step 2: Make a MemSum Summary of Each of the Retrieved Papers

```python
summaries = []
for paper in paper_list:
    summary = client.summarize(paper.id_value)
    paper = client.single_paper(paper.id_value)
    summaries.append({"id": paper.response.id_int, "title": paper.response.Title, "summary": summary.response})

for item in summaries:
    item["pure_text"] = " ".join(s.sentence_text for s in item["summary"])

# Example of a concatenated Memsum summary
summaries[0]["pure_text"]
```

Example output:

'To address these challenges, in this paper, we propose DeepProtein, which aims to benchmark mainstream and cutting-edge deep learning models on a wide range of AI-solvable protein sequence learning tasks. We investigate the performance of various deep learning models on a wide range of protein sequence learning tasks. The major contributions of our paper are summarized as • Comprehensive Benchmarking: We curate a benchmark to evaluate the performance of 8 neural network architectures (including CNNs, RNNs, transformers, and various graph neural networks) on these 7 essential protein learning tasks (including protein function prediction, protein localization prediction, protein-protein interaction prediction, antigen epitope prediction, antibody paratope prediction, CRISPR repair outcome prediction, and antibody developability prediciton), demonstrating superior performance and scalability. • User-friendly Library: We develop DeepProtein, a specialized deep learning library that integrates these neural network architectures (CNNs, RNNs, transformers, and graph neural networks) on these 7 protein-related tasks such as protein function prediction, protein localization prediction, protein-protein interaction prediction, antigen epitope prediction, and antibody developability prediciton. Concretely, we incorporate several cutting-edge neural network architectures into two groups: 1) sequential-based learning and 2) structural-based learning. Specifically, in 12 out of all the 15 tasks across various protein sequence learning tasks, the sequence-based model (CNN, RNN, and transformer) takes the top-2 position.• Among all the 12 GNN-solvable tasks (except residue-level classification), graph neural networks (GNN) obtain the best accuracy among all the methods only in two protein-protein interaction (PPI) tasks, including Yeast and Human PPI.• Among all the graph neural networks (GNNs) across the whole 12 GNN-solvable tasks (except residue-level classification), the earliest variant, GCN [Kipf and Welling, 2016], achieves the best performance in 9 tasks.• Stability.'

You can see the keys here:

`summaries[0].keys()`

Output:

`dict_keys(['id', 'title', 'summary', 'pure_text'])`

## Step 3: Extract Key Phrases from Summaries

### Option 1: Use `spaCy`

```python
import spacy

# Load spaCy model once
nlp = spacy.load("en_core_web_sm")

# Function to extract key phrases from a block of text
def extract_key_phrases_from_summary(summary_text):
    doc = nlp(summary_text)
    key_phrases = set()

    # Extract noun phrases
    for chunk in doc.noun_chunks:
        if len(chunk.text.strip()) > 2 and chunk.root.pos_ != "PRON":
            key_phrases.add(chunk.text.strip())

    # Extract selected named entities
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PERSON", "GPE", "NORP", "PRODUCT", "EVENT", "WORK_OF_ART"]:
            key_phrases.add(ent.text.strip())

    return list(key_phrases)

# Function to add key phrases to each summary dictionary
def add_key_phrases_to_summaries(summaries):
    for paper in summaries:
        # If using paper['pure_text']
        summary_text = paper.get('pure_text', '')

        # OR construct from list of SummarizationItems if 'pure_text' is missing
        if not summary_text and 'summary' in paper:
            summary_text = " ".join(getattr(item, 'sentence_text', '') for item in paper['summary'])

        key_phrases = extract_key_phrases_from_summary(summary_text)
        paper['top_phrases'] = key_phrases

    return summaries
```

`updated_summaries = add_key_phrases_to_summaries(summaries)`

### Option 2: Use `nltk`

```python
#Key Phrase Extraction Function using nltk

import nltk
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize, RegexpParser
from collections import Counter

stop_words = set(stopwords.words('english'))

# Define a simple grammar for extracting noun phrases: Adj* Noun+
chunk_grammar = "NP: {<JJ>*<NN.*>+}"
chunk_parser = RegexpParser(chunk_grammar)

def extract_key_phrases_from_summary_nltk(summary_text):
    phrases = set()

    # Tokenize sentences
    sentences = nltk.sent_tokenize(summary_text)

    for sentence in sentences:
        words = word_tokenize(sentence)
        tagged = pos_tag(words)

        # Chunking based on grammar
        tree = chunk_parser.parse(tagged)

        for subtree in tree.subtrees(filter=lambda t: t.label() == 'NP'):
            phrase = " ".join(word for word, pos in subtree.leaves())
            # Filter out very short phrases and phrases with only stopwords
            if len(phrase.split()) > 1 and not all(w.lower() in stop_words for w in phrase.split()):
                phrases.add(phrase.lower())

    return phrases
```

```python
from collections import Counter

def add_top_phrases_to_summaries(summaries):
    for paper in summaries:
        # Combine all sentence_texts into one string
        combined_text = " ".join(item.sentence_text for item in paper['summary'])

        # Extract key phrases using your existing function
        phrases = extract_key_phrases_from_summary_nltk(combined_text)

        # Count frequencies of each phrase
        phrase_counter = Counter(phrases)

        # Add top 20 phrases to the paper dict
        paper['top_phrases'] = [phrase for phrase, _ in phrase_counter.most_common(20)]
```

`add_top_phrases_to_summaries(summaries)`

`summaries[0]['top_phrases']`

Example output:

['• user-friendly library',
 'various graph neural networks',
 'protein localization prediction',
 'gcn [ kipf',
 '• comprehensive benchmarking',
 'human ppi.•',
 'essential protein',
 'deep learning models',
 'various protein sequence',
 'tasks.• stability',
 'top-2 position.•',
 'superior performance',
 'antigen epitope prediction',
 'neural network architectures',
 'wide range',
 'residue-level classification',
 'structural-based learning',
 'antibody developability prediciton',
 'protein sequence',
 'several cutting-edge neural network architectures']

View the keys:

`summaries[0].keys()`

Output:

`dict_keys(['id', 'title', 'summary', 'pure_text', 'top_phrases'])`

## Step 4: Make a GPT-4o Meta-Summary.

```python
def generate_meta_summary_from_summaries(summaries: List[Dict]) -> str:
    all_keywords = []
    for paper in summaries:
        all_keywords.extend(paper.get("top_phrases", []))
    aggregated_top_keywords = list(set(all_keywords))  # remove duplicates

    prompt_text = (
        "You are an expert research assistant. "
        "Based on the following extracted keywords and paper summaries, please write a concise meta-summary (150-200 words) "
        "that highlights the main themes, key findings, and important trends:\n\n"
        f"Top keywords: {', '.join(aggregated_top_keywords)}\n\n"
    )

    for paper in summaries:
        title = paper.get("title", "Untitled")
        summary_text = paper.get("pure_text", "")
        prompt_text += f"Title: {title}\nSummary: {summary_text}\n\n"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a scientific summarization assistant."},
            {"role": "user", "content": prompt_text}
        ],
        temperature=0.4,
        max_tokens=500
    )

    return response.choices[0].message.content.strip()
```

```python
# Generate and store meta-summary in a variable
meta_summary = generate_meta_summary_from_summaries(summaries)
```

Example output:

'The recent surge in deep learning applications for protein science has led to significant advancements in protein sequence and structure prediction, protein design, and protein-protein interaction (PPI) analysis. Central to these developments is the integration of cutting-edge neural network architectures, including convolutional neural networks (CNNs), recurrent neural networks (RNNs), transformers, and graph neural networks (GNNs). The DeepProtein library exemplifies this trend by benchmarking these models across various protein-related tasks, highlighting the superior performance of sequence-based models in most cases. Meanwhile, the MMDesign framework introduces a novel paradigm for protein design through multimodal transfer learning, emphasizing cross-modal alignment between structural and contextual modalities. In molecular property prediction, MolPROP leverages the fusion of language and graph representations, demonstrating improved performance in regression tasks. The Protein Transformer CPI model enhances protein representation learning by incorporating self-attention mechanisms, achieving significant improvements in compound-protein interaction predictions. Additionally, MuPIPR employs deep contextualized representation learning to estimate mutation effects on PPI properties, outperforming existing methods. These advancements underscore the transformative potential of deep learning and NLP techniques in protein science, driving forward the fields of protein design, structure prediction, and interaction analysis with increased accuracy and applicability.'