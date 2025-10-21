import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Konfiguracja wizualizacji
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# KROK 1: ZAŁADOWANIE DANYCH
# ============================================

# Załaduj dane
train_df = pd.read_csv('/Users/dawidsado_/PycharmProjects/UMBD/.venv/CSV files/train.csv')
test_df = pd.read_csv('/Users/dawidsado_/PycharmProjects/UMBD/.venv/CSV files/test.csv')

print("=" * 60)
print("ANALIZA EKSPLORACYJNA DANYCH TITANIC")
print("=" * 60)

# Analiza eksploracyjna danych (EDA) to wstępny etap analizy danych,
# który polega na ich badaniu i wizualizacji w celu zrozumienia ich struktury,
# wykrycia wzorców, anomalii i ukrytych zależności, bez wcześniejszego zakładania hipotez
# ja tu badam jak poniżej - podstawowe info odnośnie struktury, braków czu zmiennej docelowej. Mozna tutaj badać statystki opisowe poprawność miar

# Podstawowe informacje
print("\n📊 ROZMIAR ZBIORÓW:")
print(f"Zbiór treningowy: {train_df.shape[0]} wierszy, {train_df.shape[1]} kolumn")
print(f"Zbiór testowy: {test_df.shape[0]} wierszy, {test_df.shape[1]} kolumn")

# ============================================
# PRZEGLĄD STRUKTURY DANYCH
# ============================================

print("\n" + "=" * 60)
print("STRUKTURA DANYCH TRENINGOWYCH")
print("=" * 60)
print("\n📋 Pierwsze 5 wierszy:")
print(train_df.head())

print("\n📋 Typy danych i braki:")
print(train_df.info())

print("\n📋 Statystyki opisowe:")
print(train_df.describe())

# ============================================
# ANALIZA BRAKÓW DANYCH
# ============================================

print("\n" + "=" * 60)
print("BRAKI DANYCH")
print("=" * 60)


def analyze_missing(df, name):
    print(f"\n🔍 {name}:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Brakujące': missing,
        'Procent': missing_pct
    })
    missing_df = missing_df[missing_df['Brakujące'] > 0].sort_values('Brakujące', ascending=False)

    if len(missing_df) > 0:
        print(missing_df)
    else:
        print("✅ Brak braków danych!")
    return missing_df


train_missing = analyze_missing(train_df, "ZBIÓR TRENINGOWY")
test_missing = analyze_missing(test_df, "ZBIÓR TESTOWY")

# ============================================
# ANALIZA ZMIENNEJ DOCELOWEJ
# ============================================

print("\n" + "=" * 60)
print("ANALIZA PRZEŻYWALNOŚCI (SURVIVED)")
print("=" * 60)

survival_counts = train_df['Survived'].value_counts()
survival_pct = train_df['Survived'].value_counts(normalize=True) * 100

print(f"\n💀 Zmarło: {survival_counts[0]} osób ({survival_pct[0]:.2f}%)")
print(f"✅ Przeżyło: {survival_counts[1]} osób ({survival_pct[1]:.2f}%)")

# ============================================
# WIZUALIZACJE
# ============================================

fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('Analiza Eksploracyjna Danych Titanic', fontsize=16, fontweight='bold')

# 1. Przeżywalność
ax = axes[0, 0]
survival_counts.plot(kind='bar', ax=ax, color=['#e74c3c', '#2ecc71'])
ax.set_title('Rozkład Przeżywalności')
ax.set_xlabel('Survived (0=Nie, 1=Tak)')
ax.set_ylabel('Liczba pasażerów')
ax.set_xticklabels(['Zmarł', 'Przeżył'], rotation=0)

# 2. Przeżywalność według płci
ax = axes[0, 1]
pd.crosstab(train_df['Sex'], train_df['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71'], stacked=False
)
ax.set_title('Przeżywalność według Płci')
ax.set_xlabel('Płeć')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(['Kobieta', 'Mężczyzna'], rotation=0)

# 3. Przeżywalność według klasy
ax = axes[0, 2]
pd.crosstab(train_df['Pclass'], train_df['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71'], stacked=False
)
ax.set_title('Przeżywalność według Klasy')
ax.set_xlabel('Klasa')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(['1. klasa', '2. klasa', '3. klasa'], rotation=0)

# 4. Rozkład wieku
ax = axes[1, 0]
train_df['Age'].hist(bins=30, ax=ax, color='skyblue', edgecolor='black')
ax.set_title('Rozkład Wieku')
ax.set_xlabel('Wiek')
ax.set_ylabel('Liczba pasażerów')
ax.axvline(train_df['Age'].median(), color='red', linestyle='--', label=f'Mediana: {train_df["Age"].median():.1f}')
ax.legend()

# 5. Rozkład cen biletów
ax = axes[1, 1]
train_df['Fare'].hist(bins=30, ax=ax, color='lightcoral', edgecolor='black')
ax.set_title('Rozkład Cen Biletów')
ax.set_xlabel('Cena (Fare)')
ax.set_ylabel('Liczba pasażerów')

# 6. Liczba pasażerów według portu zaokrętowania
ax = axes[1, 2]
train_df['Embarked'].value_counts().plot(kind='bar', ax=ax, color='lightgreen')
ax.set_title('Port Zaokrętowania')
ax.set_xlabel('Port (C=Cherbourg, Q=Queenstown, S=Southampton)')
ax.set_ylabel('Liczba pasażerów')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

# 7. Rodzeństwo/Małżonkowie
ax = axes[2, 0]
train_df['SibSp'].value_counts().sort_index().plot(kind='bar', ax=ax, color='mediumpurple')
ax.set_title('Liczba Rodzeństwa/Małżonków')
ax.set_xlabel('SibSp')
ax.set_ylabel('Liczba pasażerów')

# 8. Rodzice/Dzieci
ax = axes[2, 1]
train_df['Parch'].value_counts().sort_index().plot(kind='bar', ax=ax, color='orange')
ax.set_title('Liczba Rodziców/Dzieci')
ax.set_xlabel('Parch')
ax.set_ylabel('Liczba pasażerów')

# 9. Braki danych - wizualizacja
ax = axes[2, 2]
if len(train_missing) > 0:
    train_missing['Procent'].plot(kind='barh', ax=ax, color='salmon')
    ax.set_title('Braki Danych (% w zbiorze train)')
    ax.set_xlabel('Procent brakujących')
else:
    ax.text(0.5, 0.5, 'Brak braków danych', ha='center', va='center', fontsize=12)
    ax.set_title('Braki Danych')

plt.tight_layout()
plt.show()

# ============================================
# PODSUMOWANIE KLUCZOWYCH INSIGHTS
# ============================================

print("\n" + "=" * 60)
print("🎯 KLUCZOWE WNIOSKI Z EKSPLORACJI")
print("=" * 60)

print("\n1. PRZEŻYWALNOŚĆ:")
print(f"   - Ogólna szansa przeżycia: {survival_pct[1]:.1f}%")

print("\n2. PŁEĆ:")
female_survival = train_df[train_df['Sex'] == 'female']['Survived'].mean() * 100
male_survival = train_df[train_df['Sex'] == 'male']['Survived'].mean() * 100
print(f"   - Kobiety: {female_survival:.1f}% przeżyło")
print(f"   - Mężczyźni: {male_survival:.1f}% przeżyło")

print("\n3. KLASA:")
for pclass in [1, 2, 3]:
    class_survival = train_df[train_df['Pclass'] == pclass]['Survived'].mean() * 100
    print(f"   - {pclass}. klasa: {class_survival:.1f}% przeżyło")

print("\n4. WIEK:")
print(f"   - Średni wiek: {train_df['Age'].mean():.1f} lat")
print(f"   - Mediana wieku: {train_df['Age'].median():.1f} lat")
print(f"   - Braki: {train_missing.loc['Age', 'Procent']:.1f}%")

print("\n5. NAJBARDZIEJ PROBLEMATYCZNE BRAKI:")
print(f"   - Cabin: {train_missing.loc['Cabin', 'Procent']:.1f}% (możemy to zignorowac lub stworzyć flagę)")
print(f"   - Age: {train_missing.loc['Age', 'Procent']:.1f}% (wypełnimy medianą w grupach)")
if 'Embarked' in train_missing.index:
    print(f"   - Embarked: {train_missing.loc['Embarked', 'Procent']:.1f}% (wypełnimy najczęstszą wartością)")

print("\n" + "=" * 60)
print("✅ KROK 1 ZAKOŃCZONY!")
print("=" * 60)
print("\nNastępny krok: Feature Engineering i Czyszczenie Danych")