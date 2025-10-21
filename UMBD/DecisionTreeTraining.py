import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("KROK 3: TRENING DRZEWA DECYZYJNEGO")
print("="*60)

# ============================================
# ZAŁADOWANIE PRZETWORZONYCH DANYCH
# ============================================

print("\n📂 Ładowanie przetworzonych danych...")
X_train = pd.read_csv('X_train_encoded.csv')
y_train = pd.read_csv('y_train.csv').squeeze()
X_test = pd.read_csv('X_test_encoded.csv')
test_ids = pd.read_csv('test_ids.csv').squeeze()

print(f"✅ Dane załadowane:")
print(f"   X_train: {X_train.shape}")
print(f"   y_train: {y_train.shape}")
print(f"   X_test: {X_test.shape}")

# ============================================
# PODZIAŁ NA ZBIÓR TRENINGOWY I WALIDACYJNY
# ============================================

print("\n" + "="*60)
print("PODZIAŁ DANYCH")
print("="*60)

X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f"\n📊 Rozmiary zbiorów:")
print(f"   Trening: {X_train_split.shape[0]} próbek")
print(f"   Walidacja: {X_val_split.shape[0]} próbek")
print(f"   Test (Kaggle): {X_test.shape[0]} próbek")

# ============================================
# WSTĘPNY MODEL - BASELINE
# ============================================

print("\n" + "="*60)
print("MODEL BAZOWY (BASELINE)")
print("="*60)

# Prosty model z domyślnymi parametrami
dt_baseline = DecisionTreeClassifier(random_state=42)
dt_baseline.fit(X_train_split, y_train_split)

# Predykcje
y_pred_baseline = dt_baseline.predict(X_val_split)

# Metryki
accuracy_baseline = accuracy_score(y_val_split, y_pred_baseline)
print(f"\n📊 Dokładność modelu bazowego: {accuracy_baseline:.4f} ({accuracy_baseline*100:.2f}%)")

# ============================================
# OPTYMALIZACJA HIPERPARAMETRÓW
# ============================================

print("\n" + "="*60)
print("OPTYMALIZACJA HIPERPARAMETRÓW (GridSearchCV)")
print("="*60)

# Siatka parametrów do przeszukania
param_grid = {
    'max_depth': [3, 4, 5, 6, 7, 8, 10, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4, 8],
    'criterion': ['gini', 'entropy']
}

print("\n🔍 Przeszukiwanie przestrzeni parametrów...")
print(f"   Kombinacji do przetestowania: {len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['criterion'])}")

# GridSearchCV
grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_split, y_train_split)

# Najlepszy model
best_dt = grid_search.best_estimator_

print(f"\n✅ Najlepsze parametry:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")

print(f"\n📊 Najlepsza dokładność (CV): {grid_search.best_score_:.4f} ({grid_search.best_score_*100:.2f}%)")

# ============================================
# EWALUACJA NAJLEPSZEGO MODELU
# ============================================

print("\n" + "="*60)
print("EWALUACJA MODELU")
print("="*60)

# Predykcje na zbiorze walidacyjnym
y_pred_best = best_dt.predict(X_val_split)

# Metryki
accuracy_best = accuracy_score(y_val_split, y_pred_best)
print(f"\n📊 Dokładność na zbiorze walidacyjnym: {accuracy_best:.4f} ({accuracy_best*100:.2f}%)")

# Cross-validation na pełnym zbiorze treningowym
cv_scores = cross_val_score(best_dt, X_train, y_train, cv=5, scoring='accuracy')
print(f"\n📊 Cross-Validation (5-fold):")
print(f"   Średnia: {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)")
print(f"   Odchylenie standardowe: {cv_scores.std():.4f}")
print(f"   Wyniki: {[f'{score:.4f}' for score in cv_scores]}")

# Classification Report
print("\n📊 Classification Report:")
print(classification_report(y_val_split, y_pred_best, target_names=['Zmarł', 'Przeżył']))

# Confusion Matrix
cm = confusion_matrix(y_val_split, y_pred_best)
print("\n📊 Confusion Matrix:")
print(cm)

# ============================================
# WIZUALIZACJE
# ============================================

fig = plt.figure(figsize=(20, 10))

# 1. Confusion Matrix
ax1 = plt.subplot(2, 2, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Zmarł', 'Przeżył'],
            yticklabels=['Zmarł', 'Przeżył'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Rzeczywista Klasa')
plt.xlabel('Przewidziana Klasa')

# 2. Feature Importance
ax2 = plt.subplot(2, 2, 2)
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': best_dt.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

sns.barplot(data=feature_importance, y='Feature', x='Importance', palette='viridis')
plt.title('Top 15 Najważniejszych Cech', fontsize=14, fontweight='bold')
plt.xlabel('Ważność')

# 3. Porównanie modeli
ax3 = plt.subplot(2, 2, 3)
models_comparison = pd.DataFrame({
    'Model': ['Baseline', 'Zoptymalizowany'],
    'Accuracy': [accuracy_baseline, accuracy_best]
})
sns.barplot(data=models_comparison, x='Model', y='Accuracy', palette=['coral', 'lightgreen'])
plt.title('Porównanie Modeli', fontsize=14, fontweight='bold')
plt.ylabel('Dokładność')
plt.ylim(0.7, 0.9)
for i, v in enumerate(models_comparison['Accuracy']):
    plt.text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

# 4. Cross-Validation Scores
ax4 = plt.subplot(2, 2, 4)
cv_df = pd.DataFrame({
    'Fold': [f'Fold {i+1}' for i in range(len(cv_scores))],
    'Score': cv_scores
})
sns.barplot(data=cv_df, x='Fold', y='Score', palette='coolwarm')
plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', label=f'Średnia: {cv_scores.mean():.4f}')
plt.title('Cross-Validation Scores', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy')
plt.legend()
plt.ylim(0.7, 0.9)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("\n💾 Zapisano wykres: model_evaluation.png")
plt.show()

# ============================================
# WIZUALIZACJA DRZEWA DECYZYJNEGO
# ============================================

print("\n" + "="*60)
print("WIZUALIZACJA DRZEWA DECYZYJNEGO")
print("="*60)

fig, ax = plt.subplots(figsize=(25, 15))
plot_tree(best_dt,
          feature_names=X_train.columns,
          class_names=['Zmarł', 'Przeżył'],
          filled=True,
          rounded=True,
          fontsize=10,
          ax=ax)
plt.title('Drzewo Decyzyjne - Titanic', fontsize=16, fontweight='bold', pad=20)
plt.savefig('decision_tree.png', dpi=300, bbox_inches='tight')
print("💾 Zapisano drzewo: decision_tree.png")
plt.show()

# ============================================
# TRENING NA PEŁNYM ZBIORZE I PREDYKCJA
# ============================================

print("\n" + "="*60)
print("FINALNE PRZEWIDYWANIE")
print("="*60)

print("\n🔄 Trenowanie modelu na pełnym zbiorze treningowym...")
final_model = DecisionTreeClassifier(**grid_search.best_params_, random_state=42)
final_model.fit(X_train, y_train)

print("🔮 Przewidywanie dla zbioru testowego...")
y_test_pred = final_model.predict(X_test)

# Statystyki predykcji
pred_died = (y_test_pred == 0).sum()
pred_survived = (y_test_pred == 1).sum()
survival_rate = (pred_survived / len(y_test_pred)) * 100

print(f"\n📊 Predykcje dla zbioru testowego ({len(y_test_pred)} pasażerów):")
print(f"   Zmarło (przewidywane): {pred_died} osób ({(pred_died/len(y_test_pred)*100):.2f}%)")
print(f"   Przeżyło (przewidywane): {pred_survived} osób ({survival_rate:.2f}%)")

# ============================================
# ZAPIS WYNIKÓW
# ============================================

print("\n" + "="*60)
print("ZAPIS WYNIKÓW")
print("="*60)

# Submission dla Kaggle
submission = pd.DataFrame({
    'PassengerId': test_ids,
    'Survived': y_test_pred
})
submission.to_csv('submission.csv', index=False)
print("\n✅ Zapisano plik: submission.csv (format Kaggle)")

# Szczegółowe wyniki
detailed_results = pd.DataFrame({
    'PassengerId': test_ids,
    'Predicted_Survived': y_test_pred,
    'Prediction_Label': ['Zmarł' if x == 0 else 'Przeżył' for x in y_test_pred]
})
detailed_results.to_csv('detailed_predictions.csv', index=False)
print("✅ Zapisano plik: detailed_predictions.csv (szczegółowe wyniki)")

# Zapisz model
import pickle
with open('titanic_decision_tree_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)
print("✅ Zapisano model: titanic_decision_tree_model.pkl")

# Ważność cech
feature_importance_full = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': final_model.feature_importances_
}).sort_values('Importance', ascending=False)
feature_importance_full.to_csv('feature_importance.csv', index=False)
print("✅ Zapisano ważność cech: feature_importance.csv")

print("\n" + "="*60)
print("✅ KROK 3 ZAKOŃCZONY!")
print("="*60)

print("\n🎯 PODSUMOWANIE MODELU:")
print(f"   • Dokładność (walidacja): {accuracy_best:.4f}")
print(f"   • Dokładność (CV): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"   • Parametry: max_depth={best_dt.max_depth}, criterion={best_dt.criterion}")
print(f"   • Predykcje testowe: {pred_died} zmarło, {pred_survived} przeżyło")

print("\n📁 ZAPISANE PLIKI:")
print("   1. submission.csv - gotowy do przesłania na Kaggle")
print("   2. detailed_predictions.csv - szczegółowe wyniki")
print("   3. titanic_decision_tree_model.pkl - wytrenowany model")
print("   4. feature_importance.csv - ważność cech")
print("   5. model_evaluation.png - wizualizacja metryk")
print("   6. decision_tree.png - wizualizacja drzewa")

print("\n🚀 Następny krok: Analiza Finansowa i Kalkulacja Ubezpieczeń!")