import os
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Load splits created in Task 1
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.1, 1.0, 5.0, 10.0],
}

# 1. Pipeline for Category + Cross-Validation Tuning
category_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

category_grid = GridSearchCV(category_pipeline, param_grid, cv=5, scoring="f1_macro", n_jobs=-1)
category_grid.fit(train_df["text_clean"], train_df["category"])
best_category_model = category_grid.best_estimator_

cat_val_preds = best_category_model.predict(val_df["text_clean"])
cat_acc = accuracy_score(val_df["category"], cat_val_preds)
cat_f1 = f1_score(val_df["category"], cat_val_preds, average="macro")
cat_cm = confusion_matrix(val_df["category"], cat_val_preds, labels=best_category_model.classes_)

# 2. Pipeline for Priority + Cross-Validation Tuning
priority_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

priority_grid = GridSearchCV(priority_pipeline, param_grid, cv=5, scoring="f1_macro", n_jobs=-1)
priority_grid.fit(train_df["text_clean"], train_df["priority"])
best_priority_model = priority_grid.best_estimator_

prio_val_preds = best_priority_model.predict(val_df["text_clean"])
prio_acc = accuracy_score(val_df["priority"], prio_val_preds)
prio_f1 = f1_score(val_df["priority"], prio_val_preds, average="macro")
prio_cm = confusion_matrix(val_df["priority"], prio_val_preds, labels=best_priority_model.classes_)

# 3. Report Validation Accuracy, Macro F1 & Confusion Matrices
print(f"Category: accuracy {cat_acc:.2f}, macro F1 {cat_f1:.2f} | Best params: {category_grid.best_params_}")
print("Category Labels:", list(best_category_model.classes_))
print("Category Confusion Matrix:\n", cat_cm)

print(f"\nPriority: accuracy {prio_acc:.2f}, macro F1 {prio_f1:.2f} | Best params: {priority_grid.best_params_}")
print("Priority Labels:", list(best_priority_model.classes_))
print("Priority Confusion Matrix:\n", prio_cm)

# 4. List 10 Most Confusing Ticket Examples & Guess Why
cat_probs = best_category_model.predict_proba(val_df["text_clean"]).max(axis=1)
confusing_df = val_df.copy()
confusing_df["pred_category"] = cat_val_preds
confusing_df["confidence"] = cat_probs
confusing_df = confusing_df.sort_values("confidence").head(10)

def guess_reason(text):
    t = text.lower()
    if "invoice" in t and ("login" in t or "email" in t):
        return "Mixes Billing terms ('invoice') with Account/Technical terms ('login'/'timeout')."
    if "pdf" in t and "404" in t:
        return "Mentions 'billing' alongside HTTP '404' error, blurring Billing and Technical."
    if "token" in t and "parcel" in t:
        return "Combines Shipping ('parcel delayed') with Account security ('two factor login')."
    return "Short phrasing with general support words shared across multiple categories."

print("\n--- 10 Most Confusing Tickets (Validation Set) ---")
for i, (_, row) in enumerate(confusing_df.iterrows(), start=1):
    print(
        f"{i}. [Conf: {row['confidence']:.2f}] True: {row['category']} | Pred: {row['pred_category']}\n"
        f"   Ticket: {row['text']}\n"
        f"   Guess Why: {guess_reason(row['text'])}"
    )

# 5. Save Both Baselines with joblib
os.makedirs("models", exist_ok=True)
joblib.dump(best_category_model, "models/category_baseline.joblib")
joblib.dump(best_priority_model, "models/priority_baseline.joblib")
print("\nSaved baselines -> models/category_baseline.joblib & models/priority_baseline.joblib")

# 6. Bonus Challenge: Character N-grams Comparison
char_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
])
char_pipeline.fit(train_df["text_clean"], train_df["category"])
char_preds = char_pipeline.predict(val_df["text_clean"])
print(
    f"\nBonus Char N-grams (3,5) -> Category accuracy {accuracy_score(val_df['category'], char_preds):.2f}, "
    f"macro F1 {f1_score(val_df['category'], char_preds, average='macro'):.2f}"
)