"""Compute agreement only after two independent reviewers finish labeling.
Run in Colab after uploading the completed annotation_review.csv.
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# Automatically detect comma or semicolon (Excel UTF-8 export).
df = pd.read_csv('annotation_review.csv', sep=None, engine='python', dtype={'id': str})
assert len(df) == 60 and df['id'].is_unique, 'Expected 60 unique IDs.'
pairs = {'Franco': ('Annotator1_Franco', 'Annotator2_Franco'),
         'Code-switched': ('Annotator1_CS', 'Annotator2_CS')}
results = []
a_all, b_all = [], []
for kind, (a, b) in pairs.items():
    ratings = df[[a,b]].apply(pd.to_numeric, errors='coerce')
    if ratings.isna().any().any() or not ratings.isin([0,1]).all().all():
        raise ValueError(f'{kind}: both reviewers must independently finish all 60 ratings (0 or 1).')
    x, y = ratings[a].astype(int).tolist(), ratings[b].astype(int).tolist()
    a_all.extend(x); b_all.extend(y)
    kappa = cohen_kappa_score(x, y) if len(set(x+y)) > 1 else float('nan')
    results.append({'Type':kind, 'Variants':len(x), 'Agreement (%)':100*(ratings[a]==ratings[b]).mean(), 'Cohen kappa':kappa})
results.append({'Type':'Overall', 'Variants':len(a_all),
                'Agreement (%)':100*sum(a==b for a,b in zip(a_all,b_all))/len(a_all),
                'Cohen kappa':cohen_kappa_score(a_all,b_all) if len(set(a_all+b_all))>1 else float('nan')})
out = pd.DataFrame(results)
print(out.to_string(index=False))
print('NaN kappa means undefined when both annotators use only the same single category.')
out.to_csv('annotation_agreement.csv', index=False)
