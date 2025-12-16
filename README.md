```markdown
# Physician Notetaker 

This project is implemented entirely in a single **Google Colab notebook**.  
Given a physician–patient conversation transcript, the notebook:

- Extracts structured **medical information** (Symptoms, Diagnosis, Treatment, Prognosis).
- Performs **sentiment & intent analysis** on patient utterances.
- Generates a structured **SOAP note** (Subjective, Objective, Assessment, Plan).

All logic is demonstrated on the sample conversation provided in the assignment prompt.

---

## 1. Files

- `physician_notetaker.ipynb` – main Colab/Jupyter notebook containing:
  - Preprocessing
  - Medical extraction & summarization
  - Sentiment & intent analysis
  - SOAP note generation
- `README.md` – this file.


## 2. Environment & Setup

The notebook is designed to run in **Google Colab** (Python 3.12, CPU).  
You can also run it locally with Python 3.10+ and Jupyter.

### 2.1 Install Dependencies (first cell in notebook)

Run the following in a Colab cell:

```
!pip install "numpy==1.26.4" "spacy==3.7.4" "thinc==8.2.5" -q
!pip install scispacy==0.5.4 transformers sentencepiece torch rake-nltk -q
!pip install "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz" -q
```

Then **restart the runtime** (Runtime → Restart runtime) and in a new cell:

```
import spacy
nlp_med = spacy.load("en_core_sci_sm")
nlp_med("Test sentence about neck pain.")
```

This loads the biomedical spaCy model `en_core_sci_sm` used for sentence segmentation and basic entity detection.[web:15][web:18]

---

## 3. Notebook Structure

The notebook is organized into the following sections (markdown headings):

### 3.1 Transcript Preprocessing

- Function: `parse_transcript(raw_text)`
  - Input: raw text with lines like `Physician: ...`, `Patient: ...`
  - Output: list of `{ "speaker": "physician"/"patient"/"other", "text": "..." }`.
- The sample conversation from the assignment is embedded as a multi‑line `transcript` string and converted into `turns`.

### 3.2 Medical NER-like Extraction & Structured Summary

- Uses `nlp_med = spacy.load("en_core_sci_sm")` for sentence splitting.[web:15][web:18]
- Rule‑based keyword lists:
  - `SYMPTOM_KEYWORDS`, `TREATMENT_KEYWORDS`, `DIAGNOSIS_KEYWORDS`, `PROGNOSIS_PATTERNS`.
- Function: `extract_medical_entities(text)`
  - Returns sentences related to symptoms, treatments, diagnosis, prognosis.
- Functions:
  - `extract_current_status(turns)`
  - `extract_prognosis_text(turns)`
- Function: `build_medical_summary(turns)`
  - Produces JSON:
    ```
    {
      "Patient_Name": "Janet Jones",
      "Symptoms": ["Neck pain", "Back pain", "Head impact"],
      "Diagnosis": "Whiplash injury",
      "Treatment": ["10 physiotherapy sessions", "Painkillers"],
      "Current_Status": "Patient’s own description of current pain status",
      "Prognosis": "Full recovery expected within six months"
    }
    ```
- Summary JSON is printed using:
  ```
  print(json.dumps(summary_json, indent=2, ensure_ascii=False))
  ```

### 3.3 Sentiment & Intent Analysis

- Loads a Hugging Face sentiment pipeline:
  ```
  from transformers import pipeline
  sentiment_pipe = pipeline("sentiment-analysis")
  ```
  (defaults to `distilbert-base-uncased-finetuned-sst-2-english`).[web:28]
- Function: `classify_patient_sentiment(text)`
  - Uses model `POSITIVE` / `NEGATIVE` label and confidence plus simple rules to output:
    - `Anxious`
    - `Neutral`
    - `Reassured`
- Function: `detect_patient_intent(text)`
  - Rule‑based labels:
    - `Reporting symptoms` (e.g., mentions “pain”, “hurt”)
    - `Seeking reassurance` (e.g., “worried”, “hope”, “nervous”)
    - `Expressing gratitude` (e.g., “thank you”, “appreciate”)
    - `Other`
- Function: `analyze_patient_utterances_json(turns)`
  - Applies both functions to each patient utterance.
  - Output example:
    ```
    {
      "utterance": "I'm a bit worried about my back pain, but I hope it gets better soon.",
      "Sentiment": "Anxious",
      "Intent": "Seeking reassurance"
    }
    ```
- Printed with:
  ```
  print(json.dumps(patient_analysis, indent=2, ensure_ascii=False))
  ```

### 3.4 SOAP Note Generation

- Function: `build_soap_note(turns)`
  - Uses rules on `speaker` and keywords to assign content to:
    - **Subjective**: patient’s symptoms and history.
    - **Objective**: physician’s exam findings.
    - **Assessment**: diagnosis and severity.
    - **Plan**: treatment and follow‑up.
  - Returns JSON:
    ```
    {
      "Subjective": {
        "Chief_Complaint": "Neck and back pain after car accident.",
        "History_of_Present_Illness": "..."
      },
      "Objective": {
        "Physical_Exam": "...",
        "Observations": "..."
      },
      "Assessment": {
        "Diagnosis": "Whiplash injury and lower back strain",
        "Severity": "Mild, improving"
      },
      "Plan": {
        "Treatment": "Continue usual activities, use analgesics as needed; physiotherapy as required.",
        "Follow-Up": "Return if symptoms worsen or persist beyond six months; no long-term impact expected."
      }
    }
    ```
  - Printed with:
    ```
    print(json.dumps(soap_json, indent=2, ensure_ascii=False))
    ```

SOAP structure follows standard Subjective/Objective/Assessment/Plan documentation style.[web:38][web:39][web:51]

---

## 4. How to Run the Notebook (Step by Step)

1. **Open Colab**
   - Upload `physician_notetaker.ipynb` to Google Colab.

2. **Install dependencies**
   - Run the first cell with the `!pip install ...` commands.
   - Restart runtime when prompted.

3. **Load model**
   - Run the cell with:
     ```
     import spacy
     nlp_med = spacy.load("en_core_sci_sm")
     ```

4. **Run the pipeline cells in order**
   - Section: Transcript Preprocessing → defines `parse_transcript`, `transcript`, `turns`.
   - Section: Medical NER & Structured Summary → calls `extract_medical_entities`, `build_medical_summary`.
   - Section: Sentiment & Intent → defines `classify_patient_sentiment`, `detect_patient_intent`, runs on patient turns.
   - Section: SOAP Note → defines and runs `build_soap_note`.

5. **Collect outputs**
   - `summary_json` – structured medical summary.
   - `patient_analysis` – list of utterance‑level sentiment + intent.
   - `soap_json` – SOAP note JSON.

These printed JSON objects are what you can paste into your report or export as `.json` files if needed.

---

## 5. Design Notes (Short)

- **Medical extraction** is rule‑based on top of a biomedical spaCy pipeline for simplicity in a single notebook environment.[web:15][web:18]
- **Sentiment** uses a general English DistilBERT model plus mapping to medical labels (Anxious/Neutral/Reassured) using simple heuristics.[web:28]
- **Intent** and **SOAP** are implemented as interpretable rule‑based modules tuned to the given sample conversation.

