This document provides an in-depth explanation of two workflows implemented using the `endoc-sdk` Python package to interact with the Endoc API. They demonstrate advanced research capabilities:

1. **Summarization and Keyword Extraction**: Search for academic papers, summarize their content, extract key phrases, generate a meta-summary using GPT-4o, and export results in JSON, Markdown, and PDF formats.
2. **Personalized Reading List Generation**: Build a user interest profile from saved notes and recommend new papers based on extracted keywords.

Each workflow is broken down into detailed steps, including the original code snippets, explanations of their functionality, inputs, outputs, and error handling. This guide is intended for users familiar with Python, APIs, and natural language processing (NLP).

---

## Prerequisites

### Environment Setup
- **API Keys**:
  - Endoc API key stored in the `API_KEY` environment variable.
  - OpenAI API key stored in the `OPENAI_API_KEY` environment variable for GPT-4o access.
  - Code snippet:
    ```python
    import os
    os.environ["API_KEY"] = ""  # Endoc API key
    os.environ["OPENAI_API_KEY"] = ""  # OpenAI API key
    os.environ["STAGING_GRAPHQL_URL"] = "https://se-staging.ee.ethz.ch/graphql"
    api_key = os.getenv("API_KEY")
    print(api_key)  # Outputs: rWgGs85JTPSnXRFp7S3+9hQ2tERhNPenEPzMkcHxMxg=
    ```

- **Google Drive**:
  - Mounted for file storage at `/content/drive/My Drive/sdk_check/`.
  - Code snippet:
    ```python
    from google.colab import drive
    drive.mount('/content/drive')
    # Output: Drive already mounted at /content/drive
    %cd /content/drive/My Drive/sdk_check/
    # Output: /content/drive/My Drive/sdk_check/
    ```

### Dependencies
- **Python Packages**:
  - `endoc`: Core SDK for Endoc API interactions.
  - `python-dotenv`: Load environment variables from `.env` files.
  - `pydantic`: Validate API response data structures.
  - `spacy`: NLP for key phrase extraction (Option 1).
  - `nltk`: NLP for key phrase extraction (Option 2).
  - `openai`: Interface with GPT-4o for meta-summarization.
  - `reportlab`: Generate PDF reports.
- **Installation Commands**:
  ```python
  !pip install python-dotenv
  !pip install endoc
  !pip install pydantic
  !pip install spacy
  !python -m spacy download en_core_web_sm
  !pip install nltk
  !pip install openai
  !pip install reportlab
  ```
- **NLTK Resources**:
  ```python
  import nltk
  nltk.download('punkt')
  nltk.download('averaged_perceptron_tagger')
  nltk.download('stopwords')
  nltk.download('punkt_tab')
  nltk.download('averaged_perceptron_tagger_eng')
  ```

### Imports
- Core imports for both workflows:
  ```python
  from dotenv import load_dotenv
  import endoc
  from endoc import EndocClient
  import json
  from endoc import register_service
  ```

---

## Workflow 1: Summarization and Keyword Extraction

This workflow retrieves papers based on keywords, summarizes their content using the MemSum algorithm, extracts key phrases, generates a meta-summary with GPT-4o, and exports results in multiple formats for analysis or sharing.

### Step 1: Search for Papers Based on Keywords

- **Purpose**: Retrieve academic papers relevant to specific research topics.
- **Process**:
  - Initialize an `EndocClient` with the API key:
    ```python
    client = EndocClient(api_key)
    ```
  - Use the `document_search` method to query papers with the BERT ranking algorithm and keywords `["protein folding", "deep learning"]`:
    ```python
    doc_search_result = client.document_search(
        ranking_variable="BERT",
        keywords=["protein folding", "deep learning"]
    )
    ```
  - Select the top 10 papers from the search results:
    ```python
    paper_list = doc_search_result.response.paper_list[:10]
    ```
- **Details**:
  - The `document_search` method queries the Endoc API’s GraphQL endpoint (`https://se-staging.ee.ethz.ch/graphql`).
  - Returns a `DocumentSearchData` object with a `response` field containing a `paper_list` of `PaperMetadata` objects.
  - Each `PaperMetadata` includes `collection`, `id_field`, `id_type`, and `id_value`.
- **Output**:
  - List of up to 10 `PaperMetadata` objects.
  - Example:
    ```python
    paper_list[0]  # Output: PaperMetadata(collection='S2AG', id_field='id_int', id_type='int', id_value='273098644')
    ```

### Step 2: Generate MemSum Summaries for Each Paper

- **Purpose**: Summarize the content of each retrieved paper using the MemSum algorithm.
- **Process**:
  - Iterate over the `paper_list` and:
    - Call `client.summarize(paper.id_value)` to generate a summary.
    - Call `client.single_paper(paper.id_value)` to fetch full metadata.
    - Store results in a list of dictionaries:
      ```python
      summaries = []
      for paper in paper_list:
          summary = client.summarize(paper.id_value)
          paper = client.single_paper(paper.id_value)
          summaries.append({"id": paper.response.id_int, "title": paper.response.Title, "summary": summary.response})
      ```
  - Concatenate summary sentences into a `pure_text` field for each paper:
    ```python
    for item in summaries:
        item["pure_text"] = " ".join(s.sentence_text for s in item["summary"])
    ```
- **Details**:
  - `client.summarize` returns a `SummarizationResponseData` object with a `response` field containing a list of `SummarizationItem` objects (each with `paragraph_id`, `section_id`, `sentence_id`, `sentence_text`, `tag`).
  - `client.single_paper` returns a `SinglePaperData` object with detailed metadata (`id_int`, `Title`, `Author`, etc.).
  - `pure_text` is a single string of concatenated `sentence_text` fields for use in key phrase extraction.
- **Output**:
  - List of dictionaries, each with:
    - `id`: Paper ID (integer).
    - `title`: Paper title (string).
    - `summary`: List of `SummarizationItem` objects.
    - `pure_text`: Concatenated summary text.
  - Example `pure_text`:
    ```python
    summaries[0]["pure_text"]
    # Output: "To address these challenges, in this paper, we propose DeepProtein, which aims to benchmark..."
    ```

### Step 3: Extract Key Phrases from Summaries

- **Purpose**: Identify thematic keywords or phrases from summaries to highlight key concepts.
- **Process**:
  - **Option 1: spaCy** (implemented but not used in final output):
    - Load the `en_core_web_sm` model:
      ```python
      import spacy
      nlp = spacy.load("en_core_web_sm")
      ```
    - Define a function to extract noun phrases and named entities:
      ```python
      def extract_key_phrases_from_summary(summary_text):
          doc = nlp(summary_text)
          key_phrases = set()
          for chunk in doc.noun_chunks:
              if len(chunk.text.strip()) > 2 and chunk.root.pos_ != "PRON":
                  key_phrases.add(chunk.text.strip())
          for ent in doc.ents:
              if ent.label_ in ["ORG", "PERSON", "GPE", "NORP", "PRODUCT", "EVENT", "WORK_OF_ART"]:
                  key_phrases.add(ent.text.strip())
          return list(key_phrases)
      ```
    - Apply to summaries:
      ```python
      def add_key_phrases_to_summaries(summaries):
          for paper in summaries:
              summary_text = paper.get('pure_text', '')
              if not summary_text and 'summary' in paper:
                  summary_text = " ".join(getattr(item, 'sentence_text', '') for item in paper['summary'])
              key_phrases = extract_key_phrases_from_summary(summary_text)
              paper['top_phrases'] = key_phrases
          return summaries
      updated_summaries = add_key_phrases_to_summaries(summaries)
      ```
  - **Option 2: NLTK** (used in final output):
    - Install and download NLTK resources:
      ```python
      !pip install nltk
      nltk.download('punkt')
      nltk.download('averaged_perceptron_tagger')
      nltk.download('stopwords')
      nltk.download('punkt_tab')
      nltk.download('averaged_perceptron_tagger_eng')
      ```
    - Define a function to extract noun phrases using a grammar rule (`NP: {<JJ>*<NN.*>+}`):
      ```python
      import nltk
      from nltk.corpus import stopwords
      from nltk import pos_tag, word_tokenize, RegexpParser
      from collections import Counter

      stop_words = set(stopwords.words('english'))
      chunk_grammar = "NP: {<JJ>*<NN.*>+}"
      chunk_parser = RegexpParser(chunk_grammar)

      def extract_key_phrases_from_summary_nltk(summary_text):
          phrases = set()
          sentences = nltk.sent_tokenize(summary_text)
          for sentence in sentences:
              words = word_tokenize(sentence)
              tagged = pos_tag(words)
              tree = chunk_parser.parse(tagged)
              for subtree in tree.subtrees(filter=lambda t: t.label() == 'NP'):
                  phrase = " ".join(word for word, pos in subtree.leaves())
                  if len(phrase.split()) > 1 and not all(w.lower() in stop_words for w in phrase.split()):
                      phrases.add(phrase.lower())
          return phrases
      ```
    - Apply to summaries, selecting top 20 phrases:
      ```python
      def add_top_phrases_to_summaries(summaries):
          for paper in summaries:
              combined_text = " ".join(item.sentence_text for item in paper['summary'])
              phrases = extract_key_phrases_from_summary_nltk(combined_text)
              phrase_counter = Counter(phrases)
              paper['top_phrases'] = [phrase for phrase, _ in phrase_counter.most_common(20)]
      add_top_phrases_to_summaries(summaries)
      ```
- **Details**:
  - **spaCy**: Extracts noun chunks and named entities, filtering out short phrases or pronouns.
  - **NLTK**: Uses POS tagging and chunking to identify adjective-noun phrases, filters out stop words, and limits to top 20 phrases per paper.
  - NLTK is preferred in the notebook for its simpler grammar-based approach.
- **Output**:
  - Updated `summaries` list with `top_phrases` field for each paper.
  - Example:
    ```python
    summaries[0]['top_phrases']
    # Output: ['user-friendly library', 'various graph neural networks', 'protein localization prediction', ...]
    summaries[0].keys()
    # Output: dict_keys(['id', 'title', 'summary', 'pure_text', 'top_phrases'])
    ```

### Step 4: Generate a GPT-4o Meta-Summary

- **Purpose**: Synthesize key insights across all paper summaries into a cohesive overview.
- **Process**:
  - Install OpenAI library and set API key:
    ```python
    !pip install openai
    os.environ["OPENAI_API_KEY"] = ""
    ```
  - Initialize OpenAI client:
    ```python
    import openai
    from openai import OpenAI
    from dotenv import load_dotenv

    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    ```
  - Define a function to generate the meta-summary:
    ```python
    def generate_meta_summary_from_summaries(summaries: List[Dict]) -> str:
        all_keywords = []
        for paper in summaries:
            all_keywords.extend(paper.get("top_phrases", []))
        aggregated_top_keywords = list(set(all_keywords))

        prompt_text = (
            "You are an expert research assistant. "
            "Based on the following extracted keywords and paper summaries, please write a concise meta-summary (150-200 words) "
            "that highlights the main themes, key findings, and important trends:\\n\\n"
            f"Top keywords: {', '.join(aggregated_top_keywords)}\\n\\n"
        )

        for paper in summaries:
            title = paper.get("title", "Untitled")
            summary_text = paper.get("pure_text", "")
            prompt_text += f"Title: {title}\\nSummary: {summary_text}\\n\\n"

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
  - Generate the meta-summary:
    ```python
    meta_summary = generate_meta_summary_from_summaries(summaries)
    ```
- **Details**:
  - Aggregates unique `top_phrases` from all summaries.
  - Constructs a prompt with keywords and per-paper summaries.
  - Uses GPT-4o with a temperature of 0.4 for focused output and a max of 500 tokens.
  - The system prompt ensures scientific tone and relevance.
- **Output**:
  - A 150-200 word meta-summary string.
  - Example:
    ```python
    meta_summary
    # Output: "The recent surge in deep learning applications for protein science has led to significant advancements..."
    ```

### Step 5: Export Structured Report

- **Purpose**: Save the summaries, key phrases, and meta-summary in formats suitable for analysis or sharing.
- **Process**:
  - **Option 1: JSON**:
    - Define a function to create a structured JSON report:
      ```python
      import json
      from datetime import datetime
      from typing import List, Dict

      def store_summaries_with_meta_summary(summaries: List[Dict], meta_summary: str, target_path: str):
          all_keywords = []
          for paper in summaries:
              all_keywords.extend(paper.get("top_phrases", []))
          aggregated_top_keywords = list(set(all_keywords))

          structured_data = {
              "generated_on": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
              "aggregated_top_keywords": aggregated_top_keywords,
              "meta_summary": meta_summary,
              "papers": []
          }

          for paper in summaries:
              structured_data["papers"].append({
                  "paper_id": paper.get("id"),
                  "title": paper.get("title"),
                  "summary": paper.get("pure_text", ""),
                  "extracted_key_phrases": paper.get("top_phrases", [])
              })

          with open(target_path, "w", encoding="utf-8") as f:
              json.dump(structured_data, f, indent=4, ensure_ascii=False)

          print(f"Structured report with meta-summary saved to: {target_path}")
      ```
    - Save to a JSON file:
      ```python
      store_summaries_with_meta_summary(summaries, meta_summary, "/content/drive/MyDrive/sdk_check/first")
      # Output: Structured report with meta-summary saved to: /content/drive/MyDrive/sdk_check/first
      ```
  - **Option 2: Markdown**:
    - Define a function to generate a Markdown report:
      ```python
      import os
      from datetime import datetime

      def generate_report(summaries, meta_summary, target_dir):
          os.makedirs(target_dir, exist_ok=True)
          output_path = os.path.join(target_dir, "research_report.md")

          with open(output_path, "w", encoding="utf-8") as f:
              f.write("# Research Summary Report\\n")
              f.write(f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n\\n")
              f.write("## Overall Insights\\n")
              f.write(f"{meta_summary}\\n\\n")

              for paper in summaries:
                  f.write(f"## {paper['title']}\\n")
                  f.write(f"**Paper ID:** {paper['id']}\\n\\n")
                  f.write("### Key Phrases:\\n")
                  if 'top_phrases' in paper and paper['top_phrases']:
                      for phrase in paper['top_phrases']:
                          f.write(f"- {phrase}\\n")
                  else:
                      f.write("- *(No key phrases extracted)*\\n")
                  f.write("\\n### Summary:\\n")
                  for item in paper['summary']:
                      f.write(f"- {item.sentence_text}\\n")
                  f.write("\\n---\\n\\n")

          print(f"Report generated at {output_path}")
      ```
    - Save to a Markdown file:
      ```python
      generate_report(summaries, meta_summary, "./reports")
      # Output: Report generated at ./reports/research_report.md
      ```
  - **Option 3: PDF**:
    - Install `reportlab`:
      ```python
      !pip install reportlab
      ```
    - Define a function to generate a PDF report:
      ```python
      import os
      from datetime import datetime
      from reportlab.lib.pagesizes import A4
      from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
      from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
      from reportlab.lib.enums import TA_CENTER

      def export_report_as_pdf(summaries, meta_summary, target_dir):
          os.makedirs(target_dir, exist_ok=True)
          output_path = os.path.join(target_dir, "research_report.pdf")
          doc = SimpleDocTemplate(output_path, pagesize=A4)
          story = []
          styles = getSampleStyleSheet()
          title_style = ParagraphStyle(
              name="Title",
              parent=styles["Heading1"],
              alignment=TA_CENTER,
              fontSize=22,
              spaceAfter=20
          )
          story.append(Paragraph("Research Summary Report", title_style))
          story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]))
          story.append(Spacer(1, 20))
          story.append(Paragraph("Overall Insights", styles["Heading2"]))
          story.append(Spacer(1, 10))
          story.append(Paragraph(meta_summary, styles["Normal"]))
          story.append(Spacer(1, 20))

          for paper in summaries:
              story.append(PageBreak())
              story.append(Paragraph(paper['title'], styles["Heading2"]))
              story.append(Spacer(1, 10))
              story.append(Paragraph(f"<b>Paper ID:</b> {paper['id']}", styles["Normal"]))
              story.append(Spacer(1, 10))
              story.append(Paragraph("Key Phrases:", styles["Heading3"]))
              if 'top_phrases' in paper and paper['top_phrases']:
                  for phrase in paper['top_phrases']:
                      story.append(Paragraph(f"• {phrase}", styles["Normal"]))
              else:
                  story.append(Paragraph("• (No key phrases extracted)", styles["Normal"]))
              story.append(Spacer(1, 15))
              story.append(Paragraph("Summary:", styles["Heading3"]))
              for item in paper['summary']:
                  story.append(Paragraph(f"• {item.sentence_text}", styles["Normal"]))
                  story.append(Spacer(1, 5))
              story.append(Spacer(1, 20))
              story.append(Paragraph("–––", styles["Normal"]))

          doc.build(story)
          print(f"PDF report successfully generated at: {output_path}")
      ```
    - Save to a PDF file:
      ```python
      export_report_as_pdf(summaries, meta_summary, "./reports_pdf")
      # Output: PDF report successfully generated at: ./reports_pdf/research_report.pdf
      ```
- **Details**:
  - **JSON**: Structured data for programmatic use, includes timestamp, aggregated keywords, meta-summary, and per-paper details.
  - **Markdown**: Human-readable report with sections for insights and paper details, suitable for sharing or GitHub.
  - **PDF**: Formatted document with professional styling, ideal for presentations or archiving.
- **Output**:
  - JSON file: `/content/drive/MyDrive/sdk_check/first`
  - Markdown file: `./reports/research_report.md`
  - PDF file: `./reports_pdf/research_report.pdf`

---

## Workflow 2: Personalized Reading List Generation

This workflow builds a user interest profile from saved notes and recommends new papers based on extracted keywords, exporting the results as JSON.

### Step 1: Collect Saved Papers from Notes

- **Purpose**: Gather all papers saved in the user’s note library.
- **Process**:
  - Define a list of note IDs (hardcoded for simplicity):
    ```python
    all_note_ids = ["6797279eb351bf001a5e1855"]
    ```
  - Define a function to collect paper IDs:
    ```python
    def collect_all_saved_papers(note_ids):
        all_paper_ids = set()
        for note_id in note_ids:
            note_library = client.get_note_library(note_id)
            if note_library.response:
                for paper in note_library.response:
                    all_paper_ids.add(paper.id_value)
        return list(all_paper_ids)
    ```
  - Execute:
    ```python
    all_paper_ids = collect_all_saved_papers(all_note_ids)
    print(f"Collected {len(all_paper_ids)} papers from all notes.")
    # Output: Collected 4 papers from all notes.
    ```
- **Details**:
  - `client.get_note_library` fetches notes from the Endoc API, returning a `NoteLibraryData` object with a `response` field containing paper metadata.
  - Uses a `set` to ensure unique paper IDs.
- **Output**: List of paper IDs (e.g., 4 IDs).

### Step 2: Build User Interest Profile

- **Purpose**: Extract keywords from summaries of saved papers to represent user interests.
- **Process**:
  - Reuse NLTK key phrase extraction from Workflow 1:
    ```python
    import nltk
    from nltk.corpus import stopwords
    from nltk import pos_tag, word_tokenize, RegexpParser
    from collections import Counter

    stop_words = set(stopwords.words('english'))
    chunk_grammar = "NP: {<DT>?<JJ>*<NN.*>+}"
    chunk_parser = RegexpParser(chunk_grammar)

    def extract_key_phrases_nltk(text):
        phrases = set()
        sentences = nltk.sent_tokenize(text)
        for sentence in sentences:
            words = word_tokenize(sentence)
            tagged = pos_tag(words)
            tree = chunk_parser.parse(tagged)
            for subtree in tree.subtrees(filter=lambda t: t.label() == 'NP'):
                phrase = " ".join(word for word, pos in subtree.leaves())
                phrase_words = [w.lower() for w in phrase.split()]
                if len(phrase_words) > 1 and not all(w in stop_words for w in phrase_words):
                    phrases.add(" ".join(phrase_words))
        return phrases
    ```
  - Define a function to filter key phrases:
    ```python
    def filter_keyphrases(phrases):
        filtered = []
        for phrase in phrases:
            words = word_tokenize(phrase)
            meaningful_words = [w for w in words if w.lower() not in stop_words]
            if len(meaningful_words) >= 2:
                filtered.append(phrase)
        return filtered
    ```
  - Build the interest profile:
    ```python
    def build_user_interest_profile(paper_ids):
        phrase_counter = Counter()
        for paper_id in paper_ids:
            try:
                summary_response = client.summarize(paper_id)
                summary_items = summary_response.response
                if not summary_items:
                    print(f"No summary for paper {paper_id}")
                    continue
                combined_text = " ".join(getattr(item, "sentence_text", "") for item in summary_items)
                phrases = extract_key_phrases_nltk(combined_text)
                phrase_counter.update(phrases)
            except Exception as e:
                print(f"Failed to process paper {paper_id}: {e}")
                try:
                    print("Raw response:", summary_response)
                except:
                    pass
        raw_keywords = [kw for kw, _ in phrase_counter.most_common(50)]
        filtered_keywords = filter_keyphrases(raw_keywords)
        return filtered_keywords[:5]
    ```
  - Execute:
    ```python
    interest_keywords = build_user_interest_profile(all_paper_ids)
    print(f"Built interest profile with keywords: {interest_keywords}")
    # Output: Built interest profile with keywords: ['few-shot prompting', 'a model-agnostic approach', ...]
    ```
- **Details**:
  - Summarizes each paper using `client.summarize`.
  - Extracts phrases with NLTK, counts frequencies, and filters to keep phrases with ≥2 meaningful words.
  - Selects top 5 keywords to represent user interests.
  - Includes error handling for failed API calls or empty summaries.
- **Output**: List of up to 5 keywords (e.g., `['few-shot prompting', 'model-agnostic approach', ...]`).

### Step 3: Generate Personalized Paper Recommendations

- **Purpose**: Find new papers matching user interests, excluding already saved papers.
- **Process**:
  - Define a function to search for papers and fetch metadata:
    ```python
    def generate_personalized_recommendations(keywords, exclude_paper_ids):
        if not keywords:
            print("No keywords available. Skipping recommendation.")
            return []
        search_result = client.document_search(ranking_variable="BERT", keywords=keywords)
        recommendations = []
        if search_result.response:
            for paper in search_result.response.paper_list:
                if paper.id_value in exclude_paper_ids:
                    continue
                try:
                    full_metadata = client.single_paper(paper.id_value)
                    paper_info = full_metadata.response
                    recommendations.append({
                        "paper_id": paper.id_value,
                        "title": getattr(paper_info, "Title", "N/A"),
                        "authors": [f"{a.GivenName} {a.FamilyName}" for a in getattr(paper_info, "Author", [])],
                        "year": getattr(paper_info.PublicationDate, "Year", "N/A") if paper_info.PublicationDate else "N/A",
                        "matched_keywords": keywords,
                        "abstract_excerpt": paper_info.Content.Abstract[:300] if paper_info.Content and paper_info.Content.Abstract else ""
                    })
                except Exception as e:
                    print(f"Failed to fetch metadata for paper {paper.id_value}: {e}")
        return recommendations
    ```
  - Execute:
    ```python
    if not interest_keywords:
        print("No keywords generated. Exiting.")
    else:
        recommendations = generate_personalized_recommendations(interest_keywords, exclude_paper_ids=all_paper_ids)
        print(f"Found {len(recommendations)} new paper recommendations.")
        # Output: Found 1 new paper recommendations.
    ```
- **Details**:
  - Searches using `client.document_search` with user interest keywords.
  - Filters out papers in `exclude_paper_ids` (saved papers).
  - Fetches metadata with `client.single_paper` and extracts `title`, `authors`, `year`, and `abstract_excerpt`.
  - Handles errors for failed metadata fetches.
- **Output**: List of recommendation dictionaries (e.g., 1 recommendation with `paper_id`, `title`, `authors`, etc.).

### Step 4: Export Recommendations

- **Purpose**: Save the recommended papers in a structured format.
- **Process**:
  - Define a function to export recommendations as JSON:
    ```python
    def export_recommendations(recommendations, keywords, output_path="personalized_reading_list.json"):
        data = {
            "generated_on": "2025-02-21 16:00:00",
            "based_on_all_notes": True,
            "top_matched_keywords": keywords,
            "recommendations": recommendations
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"Personalized reading list saved to {output_path}")
    ```
  - Execute:
    ```python
    export_recommendations(recommendations, interest_keywords)
    # Output: Personalized reading list saved to personalized_reading_list.json
    ```
- **Details**:
  - Creates a JSON structure with timestamp, note basis, keywords, and recommendations.
  - Saves to `personalized_reading_list.json` with proper indentation and UTF-8 encoding.
- **Output**: JSON file (`personalized_reading_list.json`) with recommendation data.

---

## Tools and Dependencies

- **Endoc SDK**: Provides API interaction methods (`document_search`, `summarize`, `single_paper`, `get_note_library`).
- **Python Libraries**:
  - `python-dotenv`: Loads environment variables.
  - `pydantic`: Validates API response structures.
  - `spacy`: NLP for key phrase extraction (Option 1).
  - `nltk`: NLP for key phrase extraction (Option 2).
  - `openai`: GPT-4o for meta-summarization.
  - `reportlab`: PDF report generation.
- **Environment**: Google Colab with Python 3.11, Google Drive for storage.
- **NLTK Resources**: `punkt`, `averaged_perceptron_tagger`, `stopwords`, `punkt_tab`, `averaged_perceptron_tagger_eng`.
- **spaCy Model**: `en_core_web_sm`.

## Outputs

- **Workflow 1**:
  - **JSON**: Structured report at `/content/drive/MyDrive/sdk_check/first` with timestamp, keywords, meta-summary, and paper details.
  - **Markdown**: Readable report at `./reports/research_report.md` with sections for insights and papers.
  - **PDF**: Formatted report at `./reports_pdf/research_report.pdf` with professional styling.

- **Workflow 2**:
  - **JSON**: Personalized reading list at `personalized_reading_list.json` with recommendations and matched keywords.

## Error Handling

- **Workflow 1**:
  - Robust API calls with implicit error handling via Pydantic validation.
  - Fallback in `add_key_phrases_to_summaries` to use `summary` if `pure_text` is missing.
- **Workflow 2**:
  - Try-except blocks in `build_user_interest_profile` and `generate_personalized_recommendations` handle API failures:
    ```python
    try:
        summary_response = client.summarize(paper_id)
    except Exception as e:
        print(f"Failed to process paper {paper_id}: {e}")
    ```
  - Skips papers with no summary or failed metadata fetches.
  - Checks for empty keywords before searching.

## Extensibility

- **Workflow 1**:
  - Add more keywords or increase `paper_list` size.
  - Support additional export formats (e.g., HTML, CSV).
  - Use alternative NLP models for key phrase extraction.
- **Workflow 2**:
  - Dynamically fetch `note_ids` from user input or API.
  - Expand keyword count or refine filtering criteria.
  - Integrate with other recommendation algorithms.

## Notes

- **Performance**: Workflow 1 processes 10 papers, which may involve multiple API calls; consider batching for efficiency.
- **API Limits**: Ensure API key has sufficient quota for repeated calls in both workflows.
- **Colab Specifics**: Google Drive mounting and file paths are Colab-specific; adapt for local environments.
- **Future Work**: Add tests for `GetNoteLibraryService` (as suggested in PR practices) and integrate CI/CD for validation.

This guide provides a thorough understanding of the `endoc-sdk` workflows, enabling researchers to replicate, extend, or adapt them for advanced academic tasks.