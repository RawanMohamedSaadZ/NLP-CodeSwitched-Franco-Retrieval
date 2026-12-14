# Paste this entire script into a new cell in the existing Colab session.
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from google.colab import files

names = [
    'train-00000-of-00001.parquet', 'validation-00000-of-00001.parquet',
    'questions_reviewed.csv', 'final_dataset.csv', 'synthetic_training.csv',
    'all_baselines.csv', 'all_baselines.png', 'before_finetuning.csv',
    'after_finetuning.csv', 'training_loss.png', 'fine_tuning_comparison.csv',
    'fine_tuning_comparison.png', 'embedding_distance.csv', 'embedding_distance.png',
    'final_evaluation_metrics.csv', 'error_analysis.csv', 'dataset_statistics.csv',
    'annotation_review.csv', 'requirements.txt', 'annotation_agreement.csv'
]
archive = 'NLP_Actual_Results.zip'
with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
    for name in names:
        p = Path(name)
        if p.is_file():
            z.write(p, p.name)
            print('Included:', name)
        else:
            print('Not found:', name)
print('Saved:', archive)
files.download(archive)
# The model is larger, so save it separately if needed.
# !zip -r fine_tuned_e5.zip fine_tuned_e5
# files.download('fine_tuned_e5.zip')
# Download the .ipynb separately using File > Download > Download .ipynb.
