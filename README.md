# Support Ticket Classification & Prioritization

## Objective
This project classifies support tickets and predicts their priority.

## Tools
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Matplotlib

## Dataset
Customer Support Ticket Dataset from Kaggle.

## Workflow
1. Load ticket dataset.
2. Clean and combine ticket text.
3. Convert text into TF-IDF features.
4. Train category classification model.
5. Train priority classification model.
6. Evaluate using accuracy, precision, recall and F1-score.
7. Save confusion matrix graphs.

## Outputs
- cleaned_tickets.csv
- category_confusion_matrix.png
- priority_confusion_matrix.png

## Run
pip install -r requirements.txt
python main.py