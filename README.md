# NASA_KC1
NASA KC1 Software Defect Prediction — Week 3
Student: Tatheer Fatima
Roll Number: 23014198-090
Group: Group 13
Project overview
This academic project performs binary software-defect prediction using the NASA KC1 dataset from OpenML (dataset ID 1067). The target attribute is defects, where False represents a non-defective module and True represents a defective module.

The submitted notebook compares three XGBoost configurations:
1. Baseline XGBoost
2. Class-weighted XGBoost
3. Tuned weighted XGBoost
The work includes dataset inspection, missing-value and duplicate analysis, duplicate-aware group splitting, model training, validation and held-out test evaluation, feature-importance analysis, SHAP interpretation, and error analysis.
Repository structure
NASA_KC1_Week3_Group13/
├── Source_Code/
│   ├── NASA_KC1_Week3_Analysis.ipynb
│   ├── NASA_KC1_Week3_Analysis.py
│   └── requirements.txt
├── Results/
│   ├── NASA_KC1_Dataset_Audit.csv
│   ├── NASA_KC1_Final_Model_Comparison.csv
│   └── NASA_KC1_Final_Confusion_Matrices.csv
├── Documentation/
│   └── NASA_KC1_Week3_Research_Report.pdf
├── Previous/
│   ├── Week_2_Submission.zip
│   └── f2.docx
└── README.md
Dataset details
- Dataset: NASA KC1
- Source: OpenML
- Dataset ID: 1067
- Records: 2,109
- Predictor features: 21
- Target: defects
- Non-defective records: 1,783 (False)
- Defective records: 326 (True)
- Missing values in the inspected feature matrix: 0
The notebook reports 917 repeated feature records. Identical feature vectors were grouped so that the same feature group would not be shared across training, validation, and test partitions. The resulting partitions contain 1,633 training records, 212 validation records, and 264 test records, with no group overlap.
Final held-out test results
Model	Accuracy	Precision	Recall	F1-score	ROC-AUC
Baseline	0.8977	0.6000	0.2069	0.3077	0.8492
Weighted	0.7500	0.2597	0.6897	0.3774	0.8270
Tuned Weighted	0.7348	0.2588	0.7586	0.3860	0.8518
The tuned weighted model achieved the highest recall (0.7586), F1-score (0.3860), and ROC-AUC (0.8518) among the three compared configurations. The baseline model achieved the highest accuracy (0.8977) and precision (0.6000). This reflects a trade-off: the tuned weighted model identifies more defective modules but produces more false-positive alerts.
How to run
1. Install Python 3 and open a terminal in the Source_Code folder.
2. Install the required libraries:
   pip install -r requirements.txt
3. Run the notebook in Jupyter Notebook, JupyterLab, or Google Colab:
   NASA_KC1_Week3_Analysis.ipynb
4. The notebook retrieves dataset 1067 from OpenML, so an internet connection is required for the dataset download.
The .py file is an exported copy of the notebook code cells. The notebook is the primary execution reference because it preserves the original cell structure and recorded outputs.
Results files
- NASA_KC1_Dataset_Audit.csv: dataset and split facts reported by the notebook.
- NASA_KC1_Final_Model_Comparison.csv: final held-out test metrics for the three models.
- NASA_KC1_Final_Confusion_Matrices.csv: confusion-matrix counts for the final test comparison.
Scope and limitation
The results apply to the NASA KC1 dataset and the experimental procedure documented in the supplied notebook and report. They should not be treated as proof of performance on other software projects or datasets.
Attribution
Tatheer Fatima — Roll Number 23014198-090 — Group 13.Software Engineering Project – NASA KC1
