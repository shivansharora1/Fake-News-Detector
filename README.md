# Fake News Detection - Project
A complete starter project for Fake News Detection using Python (NLP + ML) with a Streamlit demo.

## Contents
- train.py         -> training & evaluation script (uses scikit-learn, TF-IDF)
- app.py           -> Streamlit app for live demo (input text -> predict)
- utils.py         -> helper functions (preprocessing, model save/load)
- requirements.txt -> Python packages required
- data_instructions.txt -> links and instructions to download datasets (Kaggle)
- report.md        -> short project report (can be converted to PDF)
- presentation.pptx -> starter PPT (3 slides)
- project.zip      -> zipped project for easy download

## Quick start
1. Create a virtualenv and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Download a dataset (see data_instructions.txt) and place `fake_or_real_news.csv` in `data/`.
3. Train:
   ```bash
   python train.py --data_path data/fake_or_real_news.csv --model_out models/model.pkl
   ```
4. Run Streamlit demo:
   ```bash
   streamlit run app.py
   ```

