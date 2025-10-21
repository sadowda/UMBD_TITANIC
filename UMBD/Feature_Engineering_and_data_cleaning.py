import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# ZAŁADOWANIE DANYCH
# ============================================

train_df = pd.read_csv('/Users/dawidsado_/PycharmProjects/UMBD/.venv/CSV files/train.csv')
test_df = pd.read_csv('/Users/dawidsado_/PycharmProjects/UMBD/.venv/CSV files/test.csv')

print("=" * 60)
print("KROK 2: FEATURE ENGINEERING I PREPROCESSING")
print("=" * 60)

# Zapisz oryginalne ID dla późniejszego użycia
test_ids = test_df['PassengerId'].copy()


# ============================================
# FUNKCJA DO FEATURE ENGINEERING
# ============================================

def feature_engineering(df):
    """
    Funkcja tworząca nowe cechy i czyszcząca dane
    """
    df = df.copy()

    # 1. WYPEŁNIANIE BRAKÓW - AGE
    # Strategia: mediana w grupach (Pclass + Sex)
    print("\n🔧 Uzupełnianie braków w Age...")
    age_median = df.groupby(['Pclass', 'Sex'])['Age'].transform('median')
    df['Age'] = df['Age'].fillna(age_median)

    # 2. WYPEŁNIANIE BRAKÓW - EMBARKED
    print("🔧 Uzupełnianie braków w Embarked...")
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # 3. WYPEŁNIANIE BRAKÓW - FARE (w test może brakować)
    print("🔧 Uzupełnianie braków w Fare...")
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # 4. TYTUŁ Z IMIENIA
    print("🔧 Wyciąganie tytułu z imienia...")
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)

    # Grupowanie rzadkich tytułów
    title_mapping = {
        'Mr': 'Mr',
        'Miss': 'Miss',
        'Mrs': 'Mrs',
        'Master': 'Master',
        'Dr': 'Rare',
        'Rev': 'Rare',
        'Col': 'Rare',
        'Major': 'Rare',
        'Mlle': 'Miss',
        'Mme': 'Mrs',
        'Don': 'Rare',
        'Dona': 'Rare',
        'Lady': 'Rare',
        'Countess': 'Rare',
        'Jonkheer': 'Rare',
        'Sir': 'Rare',
        'Capt': 'Rare',
        'Ms': 'Miss'
    }
    df['Title'] = df['Title'].map(title_mapping)
    df['Title'] = df['Title'].fillna('Rare')

    # 5. WIELKOŚĆ RODZINY
    print("🔧 Tworzenie cechy wielkości rodziny...")
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # 6. CZY JEST SAM
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # 7. KATEGORIA WIELKOŚCI RODZINY
    df['FamilySizeGroup'] = pd.cut(df['FamilySize'],
                                   bins=[0, 1, 4, 20],
                                   labels=['Alone', 'Small', 'Large'])

    # 8. KATEGORIA WIEKU
    print("🔧 Tworzenie kategorii wieku...")
    df['AgeGroup'] = pd.cut(df['Age'],
                            bins=[0, 12, 18, 60, 100],
                            labels=['Child', 'Teen', 'Adult', 'Senior'])

    # 9. CZY MA KABINĘ
    print("🔧 Tworzenie flagi kabiny...")
    df['HasCabin'] = df['Cabin'].notna().astype(int)

    # 10. KATEGORIA CENY BILETU
    df['FareGroup'] = pd.qcut(df['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'], duplicates='drop')

    return df


# ============================================
# ZASTOSOWANIE FEATURE ENGINEERING
# ============================================

print("\n" + "=" * 60)
print("PRZETWARZANIE DANYCH")
print("=" * 60)

train_processed = feature_engineering(train_df)
test_processed = feature_engineering(test_df)

print("\n✅ Feature Engineering zakończony!")

# ============================================
# SPRAWDZENIE NOWYCH CECH
# ============================================

print("\n" + "=" * 60)
print("NOWE CECHY - PRZEGLĄD")
print("=" * 60)

print("\n📊 Tytuły:")
print(train_processed['Title'].value_counts())

print("\n📊 Wielkość rodziny:")
print(train_processed['FamilySize'].value_counts().sort_index())

print("\n📊 Grupy wiekowe:")
print(train_processed['AgeGroup'].value_counts())

print("\n📊 Czy ma kabinę:")
print(train_processed['HasCabin'].value_counts())

# ============================================
# WIZUALIZACJA NOWYCH CECH
# ============================================

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Wpływ Nowych Cech na Przeżywalność', fontsize=16, fontweight='bold')

# 1. Tytuł
ax = axes[0, 0]
pd.crosstab(train_processed['Title'], train_processed['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71']
)
ax.set_title('Przeżywalność według Tytułu')
ax.set_xlabel('Tytuł')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(ax.get_xticklabels(), rotation=45)

# 2. Wielkość rodziny
ax = axes[0, 1]
pd.crosstab(train_processed['FamilySizeGroup'], train_processed['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71']
)
ax.set_title('Przeżywalność według Wielkości Rodziny')
ax.set_xlabel('Wielkość Rodziny')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

# 3. Grupa wieku
ax = axes[0, 2]
pd.crosstab(train_processed['AgeGroup'], train_processed['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71']
)
ax.set_title('Przeżywalność według Grupy Wieku')
ax.set_xlabel('Grupa Wieku')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(ax.get_xticklabels(), rotation=45)

# 4. Kabina
ax = axes[1, 0]
pd.crosstab(train_processed['HasCabin'], train_processed['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71']
)
ax.set_title('Przeżywalność - Czy Ma Kabinę')
ax.set_xlabel('Ma Kabinę (0=Nie, 1=Tak)')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(['Nie', 'Tak'], rotation=0)

# 5. Czy sam
ax = axes[1, 1]
pd.crosstab(train_processed['IsAlone'], train_processed['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71']
)
ax.set_title('Przeżywalność - Czy Podróżuje Sam')
ax.set_xlabel('Czy Sam (0=Nie, 1=Tak)')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(['Nie', 'Tak'], rotation=0)

# 6. Grupa cenowa
ax = axes[1, 2]
pd.crosstab(train_processed['FareGroup'], train_processed['Survived'], normalize='index').plot(
    kind='bar', ax=ax, color=['#e74c3c', '#2ecc71']
)
ax.set_title('Przeżywalność według Ceny Biletu')
ax.set_xlabel('Grupa Cenowa')
ax.set_ylabel('Proporcja')
ax.legend(['Zmarł', 'Przeżył'])
ax.set_xticklabels(ax.get_xticklabels(), rotation=45)

plt.tight_layout()
plt.show()

# ============================================
# PRZYGOTOWANIE DANYCH DO MODELU
# ============================================

print("\n" + "=" * 60)
print("PRZYGOTOWANIE DANYCH DO MODELU")
print("=" * 60)

# Wybierz cechy do modelu
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
            'Title', 'FamilySize', 'IsAlone', 'FamilySizeGroup',
            'AgeGroup', 'HasCabin', 'FareGroup']

# Przygotuj dane
X_train = train_processed[features].copy()
y_train = train_processed['Survived'].copy()
X_test = test_processed[features].copy()

print(f"\n📊 Kształt danych treningowych: {X_train.shape}")
print(f"📊 Kształt danych testowych: {X_test.shape}")

# Kodowanie zmiennych kategorycznych
print("\n🔧 Kodowanie zmiennych kategorycznych...")

categorical_features = ['Sex', 'Embarked', 'Title', 'FamilySizeGroup', 'AgeGroup', 'FareGroup']

# One-Hot Encoding
X_train_encoded = pd.get_dummies(X_train, columns=categorical_features, drop_first=True)
X_test_encoded = pd.get_dummies(X_test, columns=categorical_features, drop_first=True)

# Upewnij się, że train i test mają te same kolumny
X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0)

print(f"\n✅ Po kodowaniu:")
print(f"   Liczba cech: {X_train_encoded.shape[1]}")
print(f"   Cechy: {list(X_train_encoded.columns)}")

# Sprawdź braki
print(f"\n🔍 Braki danych po preprocessingu:")
print(f"   Train: {X_train_encoded.isnull().sum().sum()} brakujących wartości")
print(f"   Test: {X_test_encoded.isnull().sum().sum()} brakujących wartości")

# Zapisz przetworzone dane do późniejszego użycia
train_processed.to_csv('train_processed.csv', index=False)
test_processed.to_csv('test_processed.csv', index=False)
X_train_encoded.to_csv('X_train_encoded.csv', index=False)
X_test_encoded.to_csv('X_test_encoded.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
test_ids.to_csv('test_ids.csv', index=False)

print("\n" + "=" * 60)
print("✅ KROK 2 ZAKOŃCZONY!")
print("=" * 60)
print("\n💾 Zapisane pliki:")
print("   - train_processed.csv")
print("   - test_processed.csv")
print("   - X_train_encoded.csv")
print("   - X_test_encoded.csv")
print("   - y_train.csv")
print("   - test_ids.csv")
print("\nNastępny krok: Trening Drzewa Decyzyjnego!")