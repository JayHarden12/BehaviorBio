# PA Behavioural Biometrics for Authentication — Streamlit App

This Streamlit web app provides:

- PRD viewer for `PA Behavioural Biometrics for Authentication (Chapter 1- 3) PRD.docx`.
- Dataset exploration for the extracted `data/DSL-StrongPasswordData.csv` (from `archive.zip`).
- A simple one-vs-rest authentication demo (LogReg/SVM/CNN) with ROC, EER, FAR, and FRR.

## Quick Start

1. Ensure the repo contains:
   - `archive.zip` (already extracted into `data/` as `DSL-StrongPasswordData.csv`).
   - `PA Behavioural Biometrics for Authentication (Chapter 1- 3) PRD.docx` in the workspace root.

2. (Recommended) Create and activate a virtual environment, then install dependencies:

   - Windows (PowerShell)
     ```powershell
     python -m venv .venv
     .venv\\Scripts\\Activate.ps1
     pip install -r requirements.txt
     ```

   - macOS/Linux (bash)
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

3. Run the app:

   ```bash
   streamlit run app.py
   ```

4. Navigate via the sidebar:
   - Dataset Explorer: Head, summary, and simple feature histograms.
   - Authentication Demo: Pick a user, train a model (LogReg/SVM/CNN), and view Accuracy, ROC AUC, EER, FAR, FRR, ROC curve, and threshold analysis.

## Notes

- The DOCX is parsed with a lightweight XML approach (no `python-docx` required).
- The app expects the dataset at `data/DSL-StrongPasswordData.csv`.
- Metrics shown: Accuracy, ROC AUC, and Equal Error Rate (EER). Use the threshold slider to inspect operating points.

## Troubleshooting

- If `streamlit` command is not found, ensure your virtual environment is active and dependencies installed.
- If the dataset or PRD paths are missing, verify files exist at the locations shown in the sidebar.
- If training is slow, switch to Logistic Regression and/or reduce test size.
