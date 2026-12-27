# Personalized TED Talks Recommendation System

A content-based recommendation system that helps users discover TED Talks based on their interests, topics, and content preferences.

## Live Application

**Explore the application:** [https://ted-talks-discovery-9jznbcb7mdf52eiek7ufbx.streamlit.app/](https://ted-talks-discovery-9jznbcb7mdf52eiek7ufbx.streamlit.app/)

## Project Overview

TED Talks cover a wide range of subjects, including technology, science, education, psychology, business, and personal development. Finding relevant talks among thousands of available videos can be challenging.

This project focuses on building a personalized TED Talks Recommendation System using Natural Language Processing (NLP) and Machine Learning techniques.

The system analyzes TED Talk information and recommends talks based on content similarity, helping users discover talks that match their interests.

## Objectives

- Explore and understand the TED Talks dataset.
- Perform data cleaning and Exploratory Data Analysis (EDA).
- Apply Natural Language Processing techniques to textual data.
- Build a content-based recommendation system.
- Generate relevant recommendations using text similarity.
- Evaluate recommendation performance using suitable evaluation metrics.
- Develop an interactive Streamlit application.

## Key Features

- TED Talks discovery and exploration.
- Content-based recommendations.
- TF-IDF text vectorization.
- Similarity-based recommendation results.
- Recommendations using combined textual information.
- Topic-based and transcript-based recommendation models.
- Interactive Streamlit interface.
- Talk catalog for browsing recommendations.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Natural Language Processing | TF-IDF, Text Processing |
| Recommendation Technique | Content-Based Filtering |
| Similarity Measurement | Cosine Similarity |
| Model Storage | Joblib |
| Application Development | Streamlit |
| Development Tools | Jupyter Notebook, VS Code, Git, GitHub |

## Recommendation Approach

The project follows a content-based recommendation approach.

1. **Data Collection:** Work with the TED Talks dataset.
2. **Data Cleaning:** Handle missing values, duplicates, and inconsistent data.
3. **Exploratory Data Analysis:** Analyze topics, speakers, views, duration, and textual information.
4. **Text Preprocessing:** Prepare textual features for recommendation.
5. **Feature Extraction:** Apply TF-IDF vectorization to convert text into numerical representations.
6. **Similarity Calculation:** Use cosine similarity to measure the similarity between TED Talks.
7. **Recommendation Generation:** Recommend talks based on their content similarity.
8. **Evaluation:** Assess recommendation performance using evaluation metrics.
9. **Deployment:** Build an interactive application using Streamlit.

## Project Milestones

### Milestone 1 – Data Understanding and Collection
- Dataset exploration.
- Understanding dataset features.
- Identifying relevant columns.

### Milestone 2 – Data Cleaning and Exploratory Data Analysis
- Handling missing values and duplicates.
- Data preprocessing.
- Topic, speaker, views, duration, and text analysis.
- Data visualization.

### Milestone 3 – Recommendation System Development
- Text preprocessing.
- TF-IDF vectorization.
- Content-based recommendation development.
- Recommendation model preparation.

### Milestone 4 – Evaluation and Application Deployment
- Recommendation model evaluation.
- Evaluation metrics and analysis.
- TF-IDF model and matrix preparation.
- Talk catalog generation.
- Streamlit application development.
- Application deployment.

## Evaluation Metrics

The recommendation system uses evaluation measures to assess recommendation quality:

- Precision
- Recall
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)

## Project Structure

The main project folder is `TED_Talk_Recommendation_System1`.

```text
TED_Talk_Recommendation_System1/
│
├── DATA/
│
├── output/
│
├── TED_Talks_Milestone_4_Complete/
│   │
│   └── TED_Talks_Milestone_4/
│       │
│       ├── app/
│       │   └── 1streamlit_app_redesigned.py
│       │
│       ├── data/
│       │   └── ted_talks_cleaned.csv
│       │
│       ├── models/
│       │   ├── tfidf_combined_m4.joblib
│       │   ├── tfidf_topics_m4.joblib
│       │   ├── tfidf_transcript_m4.joblib
│       │   ├── tfidf_matrix_combined_m4.joblib
│       │   ├── tfidf_matrix_topics_m4.joblib
│       │   ├── tfidf_matrix_transcript_m4.joblib
│       │   └── README.txt
│       │
│       ├── notebooks/
│       │   └── Milestone_4_Streamlit_Deployment.ipynb
│       │
│       ├── outputs/
│       │   ├── m4_sample_similarity.png
│       │   └── talk_catalog_m4.csv
│       │
│       ├── requirements.txt
│       └── README.md
│
├── ted_talks_cleaned.csv
├── .gitignore
└── README.md
```

*Note: This is a simplified representation of the main project and Milestone 4 structure.*

## Application Screenshots

Screenshots of the deployed TED Talks Recommendation System will be added here to demonstrate the application's interface and recommendation functionality.

### 1. Home Page

<img width="1920" height="2343" alt="screencapture-ted-talks-discovery-9jznbcb7mdf52eiek7ufbx-streamlit-app-2026-12-16-19_14_34" src="https://github.com/user-attachments/assets/3fab0b1a-7b9f-4d50-b45c-79330a8701d9" />

### 2. TED Talks Ecplore

<img width="1920" height="2163" alt="screencapture-ted-talks-discovery-9jznbcb7mdf52eiek7ufbx-streamlit-app-explore-2026-12-16-19_16_52" src="https://github.com/user-attachments/assets/0e7f722c-f477-4f9b-b874-90847d699fc9" />


### 3. Recommendation Results

<img width="1920" height="2075" alt="image" src="https://github.com/user-attachments/assets/a71de4e1-b468-420d-9b6b-ef1a78851fa5" />


### 4. Ted Talks Insights
<img width="1920" height="2799" alt="screencapture-ted-talks-discovery-9jznbcb7mdf52eiek7ufbx-streamlit-app-insights-2026-12-16-19_18_46" src="https://github.com/user-attachments/assets/06fcf214-ba53-4b72-9ce3-2e3739537598" />



## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/springboardmentor0702-lgtm/Personalized-TED-Talks-Recommendation-System.git
```

### 2. Navigate to the project folder

```bash
cd Personalized-TED-Talks-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

Navigate to the Milestone 4 project folder:

```bash
cd TED_Talks_Milestone_4_Complete/TED_Talks_Milestone_4
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app/1streamlit_app_redesigned.py
```

The application will open in your browser.

## Future Improvements

- Personalized recommendations based on user preferences.
- Improved recommendation ranking.
- Advanced NLP techniques and semantic similarity.
- User feedback and recommendation refinement.
- Enhanced search and filtering functionality.

## Project Information

**Project Name:** Personalized TED Talks Recommendation System

**Project Type:** Machine Learning and Natural Language Processing

**Domain:** Recommendation Systems

**Application:** Streamlit

**Repository:** [GitHub – Personalized TED Talks Recommendation System](https://github.com/springboardmentor0702-lgtm/Personalized-TED-Talks-Recommendation-System)

**Live Demo:** https://ted-talks-discovery-9jznbcb7mdf52eiek7ufbx.streamlit.app/

---

Developed as a project focused on applying Natural Language Processing and Machine Learning to build a content-based recommendation system.
<img width="5548" height="4192" alt="springboardmentor0702-lgtm-personalized-ted-talks-recommendation-system-diagram" src="https://github.com/user-attachments/assets/987358a8-602a-48ad-8e17-9262e7662d2d" />

