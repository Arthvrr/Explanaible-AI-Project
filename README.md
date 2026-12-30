# XAI Project (2026/27) - P7: Attention and Input Attribution

This repository contains the code, data, and deliverables for our Explanaible AI (XAI) project, carried out as part of the University of Padua course.

## 👥 Team

* **Arthur Louette** (Team Referee)
* **Aleš Manuel Papáček**

## 📌 Project Description

The **P7 (Attention and Input Attribution)** project explores the mechanistic interpretability of models based on the Transformer architecture. The objective is to investigate whether attention weights identify the same evidence (tokens) as input attribution methods.

We compare head-averaged attention, attention rollout, and Integrated Gradients. Our evaluation relies on perturbing specific tokens and performing targeted attention head ablation to measure the actual changes in the model's predictions.

## 📂 Repository Structure

* `notebooks/`: Jupyter notebooks with our experiments and visualizations.
  * `case_study.ipynb`: case study of attention and attribution on a single example sentence.
  * `demo_end_to_end.ipynb`: the whole analysis on DistilBERT.
  * `model_comparison.ipynb`: the same question on five models. It only loads saved results.
* `src/`: `p7.py` computes the results for the model comparison.
* `results/`: figures and tables.
* `report/`: LaTeX source of our final report (limited to 5 pages).
* `requirements.txt`: Python dependencies.

The SST-2 dataset is downloaded from Hugging Face by the code, so it is not stored here.

## 🚀 How to Reproduce the Experiments

To ensure the reproducibility of our experiments, please follow these steps:

1. **Clone the repository:**

   ```bash
   git clone https://github.com/Arthvrr/Explanaible-AI-Project.git
   cd Explanaible-AI-Project
   ```

2. **Create and activate a virtual environment (optional but recommended):**

   ```bash
   python -m venv xai-env
   source xai-env/bin/activate  # On Mac/Linux
   ```

3. **Install the dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Notebook:** Open the notebook files using Jupyter or VS Code and execute the cells sequentially. The pre-trained model will be automatically downloaded from Hugging Face during the first execution.

5. **Recompute the model comparison** (optional, a GPU is recommended):

   ```bash
   python src/p7.py tinybert distilbert bert roberta gpt2
   ```

## 🤖 Use of Artificial Intelligence Tools

In accordance with the project guidelines, the use of AI tools (LLMs) was permitted and is documented here. Coding assistants (e.g., Gemini, Claude) were used throughout this project to:

- Speed up the implementation of standard Python functions (data processing and pandas manipulation).
- Generate the basic structure of Matplotlib/Seaborn visualizations.

All experimental decisions, the selection of standard evaluation metrics, and the critical analysis of the results are strictly the result of our own human contribution. Every AI-generated component was manually reviewed and validated.

## ⚖️ Assessment and Deliverables

This project was designed to meet the course assessment criteria:

- **Understanding:** Clear explanations of the XAI concepts and methods used.
- **Experimental Quality:** Justification of the implementation, evaluation metrics, and interpretation of the results.
- **Communication:** Concise presentation and critical discussion of the limitations of our explanations.