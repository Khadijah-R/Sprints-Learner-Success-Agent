# Sprints AI-Powered Learner Success & Support Agent

## Project Overview

The **Sprints Learner Success & Support Agent** is an AI-powered prototype designed to support learner success by identifying potential dropout risk and routing learner support messages to appropriate support categories.

The project integrates data analysis, SQL, machine learning, deep learning, natural language processing, FastAPI, and n8n automation across four development sprints.

## Project Objectives

- Analyze learner engagement and academic performance.
- Identify potential dropout risk using machine learning.
- Explore weekly learner performance patterns using an LSTM model.
- Analyze learner feedback using NLP techniques.
- Automatically route support messages through an API and n8n workflow.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data processing and application development |
| Pandas & NumPy | Data cleaning and analysis |
| SQL & SQLite | Database design and analytics |
| PyTorch | MLP and LSTM models |
| TextBlob | Sentiment analysis |
| spaCy | Named entity recognition |
| Gensim | Word2Vec embeddings |
| FastAPI | REST API development |
| n8n | Workflow automation |
| Google Colab | Notebook development and experimentation |

## Project Structure

```text
sprints_capstone/
├── data/
├── database/
├── models/
├── notebooks/
├── n8n_workflows/
├── docs/
└── scripts/
```

### Folder Contents

- **data/** – Original and cleaned learner datasets and exported embeddings.
- **database/** – SQLite database, schema design, SQL queries and analytical exports.
- **models/** – Trained MLP, LSTM and Word2Vec model artifacts.
- **notebooks/** – Jupyter notebooks documenting all four sprints.
- **n8n_workflows/** – Exported learner support automation workflow.
- **docs/** – Final evaluation report and architecture presentation.
- **scripts/** – Python API, model training and NLP pipeline scripts.

## Sprint Implementation

### Sprint 1 – Data Foundations and SQL Analytics

- Audited and cleaned learner data.
- Investigated missing values and duplicate records.
- Created a relational SQLite database.
- Designed database tables and relationships.
- Developed SQL queries to analyze learner outcomes and assessment performance.

### Sprint 2 – MLP Dropout Prediction

- Developed a feed-forward neural network using PyTorch.
- Used early learner performance information from Weeks 1 and 2.
- Applied preprocessing and stratified train, validation and test splits.
- Evaluated the model using accuracy, precision, recall and F1-score.

**Test results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.80 |
| Precision | 0.50 |
| Recall | 1.00 |
| F1-score | 0.667 |

### Sprint 3 – LSTM Sequence Modeling

- Developed an LSTM model using weekly learner performance sequences.
- Investigated temporal learning patterns.
- Extracted latent representations and explored them using PCA.
- Evaluated test predictions using classification metrics.

**Test results:**

| Metric | Result |
|---|---:|
| Accuracy | 1.00 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-score | 1.00 |

### Sprint 4 – NLP and Automated Learner Support

- Analyzed learner feedback using sentiment analysis.
- Extracted named entities using spaCy.
- Developed a custom Word2Vec model.
- Built a FastAPI `/analyze` endpoint.
- Integrated FastAPI with an n8n webhook workflow.

The workflow supports three routing categories:

- `human_support`
- `curriculum_support`
- `general_support`

All three routing branches were tested successfully.

## System Architecture

1. Learner data is cleaned and stored in a relational database.
2. MLP and LSTM models analyze learner performance and dropout risk.
3. NLP techniques process learner feedback.
4. FastAPI exposes the feedback analysis functionality.
5. n8n receives messages, calls the API and routes the results.

## Running the Project

### Notebooks

Open the notebooks in Google Colab or Jupyter Notebook. Start with Sprint 1 and proceed through Sprint 4.

### FastAPI

The API implementation is available in:

```text
scripts/api.py
```

The API exposes the `/analyze` endpoint. Refer to the API implementation and notebook for its dependencies and startup configuration.

### n8n Workflow

The exported workflow is available in:

```text
n8n_workflows/Sprints_Learner_Support_Agent.json
```

Import the JSON file into n8n and configure the webhook and API connection before execution.

## Model Evaluation and Limitations

The project dataset contains only **25 learners**. Consequently, the test sets are very small, and model evaluation results should be considered preliminary rather than evidence of reliable real-world predictive performance.

Other limitations include:

- Small training and testing datasets.
- Limited generalizability of model predictions.
- Rule-based support routing rather than a fully autonomous LLM-based system.
- Limited NLP training data for sentiment analysis and Word2Vec.

Human review is recommended for important learner support and intervention decisions.

## Future Improvements

- Collect a larger and more representative learner dataset.
- Improve model validation using more robust evaluation strategies.
- Refine NLP classification and topic extraction.
- Introduce confidence-based escalation and human review.
- Deploy the API and workflow in a persistent production environment.
- Monitor model performance and workflow reliability.

## Project Deliverables

The repository includes:

- Four-sprint implementation notebooks.
- Cleaned learner data and database artifacts.
- Trained model artifacts.
- FastAPI implementation.
- Exported n8n workflow.
- Model evaluation report (PDF).
- Architecture presentation (PDF).

---

**Project:** Sprints AI-Powered Learner Success & Support Agent  
**Author:** Khadijah R  
**Repository:** [Sprints-Learner-Success-Agent](https://github.com/Khadijah-R/Sprints-Learner-Success-Agent)
