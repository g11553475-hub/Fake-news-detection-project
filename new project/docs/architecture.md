# System Architecture

```mermaid
flowchart TD
 A[User enters news text] --> B[Streamlit interface]
 B --> C[Text preprocessing]
 C --> D[TF-IDF vectorizer]
 D --> E[Trained ML classifier]
 E --> F[REAL-like / FAKE-like prediction]
 F --> G[Result displayed]
 F --> H[(SQLite prediction history)]
 I[Labelled dataset] --> J[Training script]
 J --> C
 J --> K[Model comparison]
 J --> L[Saved model]
 L --> E
```
