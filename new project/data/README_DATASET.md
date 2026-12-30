# Dataset setup

Recommended academic dataset: ISOT Fake News Dataset (commonly distributed as `True.csv` and `Fake.csv`).

1. Obtain the dataset from its original academic/source page or a reputable dataset repository.
2. Place `True.csv` and `Fake.csv` in this `data/` directory.
3. The training script reads the `text` column from each file and assigns labels based on the filename.
4. Do not use the small illustrative examples as the final training dataset.

Alternative: create `data/news.csv` with exactly these columns:
- `text`: news article text
- `label`: REAL or FAKE

Important:
- Check dataset licensing and cite the dataset in your report.
- Keep the dataset source, collection date and class counts in your documentation.
- Avoid claiming that model performance on this dataset represents real-world fact-checking accuracy.
