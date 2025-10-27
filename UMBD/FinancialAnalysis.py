import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 70)
print("KROK 4: ANALIZA FINANSOWA I KALKULACJA UBEZPIECZEŃ")
print("(TYLKO PASAŻEROWIE - BEZ ZAŁOGI)")
print("=" * 70)

# ============================================
# ZAŁOŻENIA BIZNESOWE
# ============================================

print("\n" + "=" * 70)
print("📋 ZAŁOŻENIA BIZNESOWE")
print("=" * 70)

# Kwoty odszkodowań (USD, rok 1912)
COMPENSATION_DEATH = 1_000  # Odszkodowanie za śmierć
COMPENSATION_SURVIVAL = 50  # Odszkodowanie za przeżycie (trauma, utrata majątku)

# Procent ubezpieczonych pasażerów według klasy
INSURANCE_RATE = {
    1: 0.85,  # 85% pasażerów 1. klasy było ubezpieczonych
    2: 0.70,  # 70% pasażerów 2. klasy było ubezpieczonych
    3: 0.45  # 45% pasażerów 3. klasy było ubezpieczonych
}

# Bufor bezpieczeństwa
SAFETY_BUFFER = 0.10  # 10% bufor na nieprzewidziane sytuacje

print(f"\n💰 KWOTY ODSZKODOWAŃ:")
print(f"   Śmierć pasażera: ${COMPENSATION_DEATH:,}")
print(f"   Przeżycie pasażera: ${COMPENSATION_SURVIVAL:,}")

print(f"\n📊 PROCENT UBEZPIECZONYCH PASAŻERÓW:")
for pclass, rate in INSURANCE_RATE.items():
    print(f"   {pclass}. klasa: {rate * 100:.0f}%")

print(f"\n🛡️ BUFOR BEZPIECZEŃSTWA: {SAFETY_BUFFER * 100:.0f}%")

# ============================================
# ZAŁADOWANIE DANYCH I PREDYKCJI
# ============================================

print("\n" + "=" * 70)
print("📂 ZAŁADOWANIE DANYCH")
print("=" * 70)

# Załaduj dane treningowe (znane wyniki)
train_df = pd.read_csv('train_processed.csv')

# Załaduj dane testowe z predykcjami
test_df = pd.read_csv('test_processed.csv')
predictions = pd.read_csv('detailed_predictions.csv')

# Połącz dane testowe z predykcjami
test_df = test_df.merge(predictions[['PassengerId', 'Predicted_Survived']],
                        on='PassengerId', how='left')

print(f"\n✅ Załadowano:")
print(f"   Pasażerowie ze znanym losem (train): {len(train_df)}")
print(f"   Pasażerowie z przewidywanym losem (test): {len(test_df)}")
print(f"   RAZEM PASAŻERÓW: {len(train_df) + len(test_df)}")

# ============================================
# ANALIZA PASAŻERÓW ZE ZNANYM LOSEM (TRAIN)
# ============================================

print("\n" + "=" * 70)
print("📊 ANALIZA: PASAŻEROWIE ZE ZNANYM LOSEM")
print("=" * 70)

# Statystyki według klasy
train_stats = []
for pclass in [1, 2, 3]:
    pclass_data = train_df[train_df['Pclass'] == pclass]
    total = len(pclass_data)
    died = (pclass_data['Survived'] == 0).sum()
    survived = (pclass_data['Survived'] == 1).sum()
    insured = int(total * INSURANCE_RATE[pclass])

    train_stats.append({
        'Klasa': pclass,
        'Ogółem': total,
        'Zmarło': died,
        'Przeżyło': survived,
        'Ubezpieczonych': insured,
        'Ubezp_Zmarło': int(died * INSURANCE_RATE[pclass]),
        'Ubezp_Przeżyło': int(survived * INSURANCE_RATE[pclass])
    })

train_stats_df = pd.DataFrame(train_stats)
print("\n" + train_stats_df.to_string(index=False))

# Kalkulacja kosztów dla train
train_compensation = []
for _, row in train_stats_df.iterrows():
    death_cost = row['Ubezp_Zmarło'] * COMPENSATION_DEATH
    survival_cost = row['Ubezp_Przeżyło'] * COMPENSATION_SURVIVAL
    total_cost = death_cost + survival_cost

    train_compensation.append({
        'Klasa': row['Klasa'],
        'Koszt_Śmierć': death_cost,
        'Koszt_Przeżycie': survival_cost,
        'Koszt_Całkowity': total_cost
    })

train_comp_df = pd.DataFrame(train_compensation)

print(f"\n💰 KOSZTY ODSZKODOWAŃ (znany los):")
for _, row in train_comp_df.iterrows():
    print(f"   {int(row['Klasa'])}. klasa: ${row['Koszt_Całkowity']:,.0f}")
    print(f"      - Śmierć: ${row['Koszt_Śmierć']:,.0f}")
    print(f"      - Przeżycie: ${row['Koszt_Przeżycie']:,.0f}")

train_total = train_comp_df['Koszt_Całkowity'].sum()
print(f"\n   📌 RAZEM (znany los): ${train_total:,.0f}")

# ============================================
# ANALIZA PASAŻERÓW Z PRZEWIDYWANYM LOSEM (TEST)
# ============================================

print("\n" + "=" * 70)
print("🔮 ANALIZA: PASAŻEROWIE Z PRZEWIDYWANYM LOSEM")
print("=" * 70)

# Statystyki według klasy
test_stats = []
for pclass in [1, 2, 3]:
    pclass_data = test_df[test_df['Pclass'] == pclass]
    total = len(pclass_data)
    died = (pclass_data['Predicted_Survived'] == 0).sum()
    survived = (pclass_data['Predicted_Survived'] == 1).sum()
    insured = int(total * INSURANCE_RATE[pclass])

    test_stats.append({
        'Klasa': pclass,
        'Ogółem': total,
        'Zmarło_Pred': died,
        'Przeżyło_Pred': survived,
        'Ubezpieczonych': insured,
        'Ubezp_Zmarło': int(died * INSURANCE_RATE[pclass]),
        'Ubezp_Przeżyło': int(survived * INSURANCE_RATE[pclass])
    })

test_stats_df = pd.DataFrame(test_stats)
print("\n" + test_stats_df.to_string(index=False))

# Kalkulacja kosztów dla test
test_compensation = []
for _, row in test_stats_df.iterrows():
    death_cost = row['Ubezp_Zmarło'] * COMPENSATION_DEATH
    survival_cost = row['Ubezp_Przeżyło'] * COMPENSATION_SURVIVAL
    total_cost = death_cost + survival_cost

    test_compensation.append({
        'Klasa': row['Klasa'],
        'Koszt_Śmierć': death_cost,
        'Koszt_Przeżycie': survival_cost,
        'Koszt_Całkowity': total_cost
    })

test_comp_df = pd.DataFrame(test_compensation)

print(f"\n💰 KOSZTY ODSZKODOWAŃ (przewidywany los):")
for _, row in test_comp_df.iterrows():
    print(f"   {int(row['Klasa'])}. klasa: ${row['Koszt_Całkowity']:,.0f}")
    print(f"      - Śmierć: ${row['Koszt_Śmierć']:,.0f}")
    print(f"      - Przeżycie: ${row['Koszt_Przeżycie']:,.0f}")

test_total = test_comp_df['Koszt_Całkowity'].sum()
print(f"\n   📌 RAZEM (przewidywany los): ${test_total:,.0f}")

# ============================================
# CAŁKOWITA KALKULACJA
# ============================================

print("\n" + "=" * 70)
print("💵 CAŁKOWITA KALKULACJA UBEZPIECZENIOWA")
print("=" * 70)

subtotal = train_total + test_total
buffer_amount = subtotal * SAFETY_BUFFER
total_with_buffer = subtotal + buffer_amount

print(f"\n📊 Podsumowanie kosztów:")
print(f"   Pasażerowie (znany los):        ${train_total:>15,.0f}")
print(f"   Pasażerowie (przewidywany los): ${test_total:>15,.0f}")
print(f"   " + "-" * 50)
print(f"   SUMA CZĘŚCIOWA:                 ${subtotal:>15,.0f}")
print(f"   Bufor bezpieczeństwa ({SAFETY_BUFFER * 100:.0f}%):     ${buffer_amount:>15,.0f}")
print(f"   " + "=" * 50)
print(f"   💰 CAŁKOWITA KWOTA:              ${total_with_buffer:>15,.0f}")

# Statystyki ogólne
total_people = len(train_df) + len(test_df)
total_died = (train_df['Survived'] == 0).sum() + (test_df['Predicted_Survived'] == 0).sum()
total_survived = total_people - total_died
total_insured = (train_stats_df['Ubezpieczonych'].sum() +
                 test_stats_df['Ubezpieczonych'].sum())

print(f"\n📊 Statystyki ogólne:")
print(f"   Wszystkich pasażerów: {total_people}")
print(f"   Zmarło: {total_died} ({total_died / total_people * 100:.1f}%)")
print(f"   Przeżyło: {total_survived} ({total_survived / total_people * 100:.1f}%)")
print(f"   Ubezpieczonych: {total_insured} ({total_insured / total_people * 100:.1f}%)")
print(f"   Średni koszt na ubezpieczoną osobę: ${total_with_buffer / total_insured:,.0f}")

# ============================================
# WIZUALIZACJE
# ============================================

fig = plt.figure(figsize=(16, 12))
fig.suptitle('Analiza Finansowa Ubezpieczeń Titanic - TYLKO PASAŻEROWIE',
             fontsize=18, fontweight='bold')

# 1. Podział kosztów według grupy
ax1 = plt.subplot(2, 3, 1)
costs_by_group = pd.DataFrame({
    'Grupa': ['Pasażerowie\n(znany los)', 'Pasażerowie\n(przewid.)', 'Bufor\n(10%)'],
    'Koszt': [train_total, test_total, buffer_amount]
})
colors = ['#3498db', '#9b59b6', '#95a5a6']
bars = ax1.bar(costs_by_group['Grupa'], costs_by_group['Koszt'], color=colors,
               edgecolor='black', linewidth=1.5)
ax1.set_title('Podział Kosztów według Grupy', fontsize=12, fontweight='bold')
ax1.set_ylabel('Koszt (USD)', fontsize=10)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1e6:.1f}M'))
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height,
             f'${height / 1e6:.2f}M', ha='center', va='bottom', fontsize=9, fontweight='bold')

# 2. Koszty według klasy (pasażerowie)
ax2 = plt.subplot(2, 3, 2)
combined_comp = pd.concat([train_comp_df, test_comp_df])
class_costs = combined_comp.groupby('Klasa')['Koszt_Całkowity'].sum().reset_index()
class_costs['Klasa'] = class_costs['Klasa'].astype(int).astype(str) + '. klasa'
bars = ax2.bar(class_costs['Klasa'], class_costs['Koszt_Całkowity'],
               color=['#2ecc71', '#f39c12', '#e74c3c'], edgecolor='black', linewidth=1.5)
ax2.set_title('Koszty według Klasy Pasażerów', fontsize=12, fontweight='bold')
ax2.set_ylabel('Koszt (USD)', fontsize=10)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1e6:.1f}M'))
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2., height,
             f'${height / 1e6:.2f}M', ha='center', va='bottom', fontsize=9, fontweight='bold')

# 3. Śmierć vs Przeżycie
ax3 = plt.subplot(2, 3, 3)
death_survival = pd.DataFrame({
    'Typ': ['Śmierć', 'Przeżycie'],
    'Koszt': [
        train_comp_df['Koszt_Śmierć'].sum() + test_comp_df['Koszt_Śmierć'].sum(),
        train_comp_df['Koszt_Przeżycie'].sum() + test_comp_df['Koszt_Przeżycie'].sum()
    ]
})
bars = ax3.bar(death_survival['Typ'], death_survival['Koszt'],
               color=['#c0392b', '#27ae60'], edgecolor='black', linewidth=1.5)
ax3.set_title('Koszty: Śmierć vs Przeżycie', fontsize=12, fontweight='bold')
ax3.set_ylabel('Koszt (USD)', fontsize=10)
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1e6:.1f}M'))
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2., height,
             f'${height / 1e6:.2f}M', ha='center', va='bottom', fontsize=9, fontweight='bold')

# 4. Procent ubezpieczonych według klasy
ax4 = plt.subplot(2, 3, 4)
insurance_rates = pd.DataFrame({
    'Klasa': ['1. klasa', '2. klasa', '3. klasa'],
    'Procent': [INSURANCE_RATE[1] * 100, INSURANCE_RATE[2] * 100, INSURANCE_RATE[3] * 100]
})
bars = ax4.bar(insurance_rates['Klasa'], insurance_rates['Procent'],
               color=['#2ecc71', '#f39c12', '#e74c3c'],
               edgecolor='black', linewidth=1.5)
ax4.set_title('Procent Ubezpieczonych według Klasy', fontsize=12, fontweight='bold')
ax4.set_ylabel('Procent (%)', fontsize=10)
ax4.set_ylim(0, 100)
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2., height,
             f'{height:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

# 5. Podział całkowitej kwoty (pie chart)
ax5 = plt.subplot(2, 3, 5)
pie_data = [train_total, test_total, buffer_amount]
pie_labels = ['Pasażerowie\n(znany)', 'Pasażerowie\n(przewid.)', 'Bufor\n(10%)']
colors_pie = ['#3498db', '#9b59b6', '#95a5a6']
wedges, texts, autotexts = ax5.pie(pie_data, labels=pie_labels, autopct='%1.1f%%',
                                   colors=colors_pie, startangle=90,
                                   textprops={'fontsize': 9, 'fontweight': 'bold'})
ax5.set_title('Udział w Całkowitej Kwocie', fontsize=12, fontweight='bold')

# 6. Statystyki pasażerów
ax6 = plt.subplot(2, 3, 6)
people_stats = pd.DataFrame({
    'Kategoria': ['Zmarło', 'Przeżyło', 'Ubezpieczonych'],
    'Liczba': [total_died, total_survived, total_insured],
    'Kolor': ['#e74c3c', '#2ecc71', '#3498db']
})
bars = ax6.barh(people_stats['Kategoria'], people_stats['Liczba'],
                color=people_stats['Kolor'], edgecolor='black', linewidth=1.5)
ax6.set_title('Statystyki Pasażerów', fontsize=12, fontweight='bold')
ax6.set_xlabel('Liczba osób', fontsize=10)
for i, bar in enumerate(bars):
    width = bar.get_width()
    pct = (width / total_people) * 100
    ax6.text(width, bar.get_y() + bar.get_height() / 2.,
             f' {int(width)} ({pct:.1f}%)',
             ha='left', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('financial_analysis_passengers_only.png', dpi=300, bbox_inches='tight')
print("\n💾 Zapisano wykres: financial_analysis_passengers_only.png")
plt.show()

# ============================================
# EKSPORT RAPORTU
# ============================================

print("\n" + "=" * 70)
print("📄 GENEROWANIE RAPORTU")
print("=" * 70)

# Raport finansowy
financial_report = {
    'Kategoria': [
        'Pasażerowie (znany los)',
        'Pasażerowie (przewidywany los)',
        'Suma częściowa',
        'Bufor bezpieczeństwa (10%)',
        'CAŁKOWITA KWOTA'
    ],
    'Kwota_USD': [
        train_total,
        test_total,
        subtotal,
        buffer_amount,
        total_with_buffer
    ]
}
financial_report_df = pd.DataFrame(financial_report)
financial_report_df.to_csv('financial_report_passengers_only.csv', index=False)
print("✅ Zapisano: financial_report_passengers_only.csv")

# Szczegółowy raport
detailed_report = {
    'Metryka': [
        'Wszystkich pasażerów',
        'Zmarło (ogółem)',
        'Przeżyło (ogółem)',
        'Śmiertelność (%)',
        'Ubezpieczonych osób',
        'Procent ubezpieczonych (%)',
        'Całkowita kwota odszkodowań',
        'Średni koszt na ubezpieczoną osobę',
        'Bufor bezpieczeństwa',
        'Kwota z buforem'
    ],
    'Wartość': [
        total_people,
        total_died,
        total_survived,
        f"{total_died / total_people * 100:.2f}",
        total_insured,
        f"{total_insured / total_people * 100:.2f}",
        f"${subtotal:,.0f}",
        f"${total_with_buffer / total_insured:,.0f}",
        f"${buffer_amount:,.0f}",
        f"${total_with_buffer:,.0f}"
    ]
}
detailed_report_df = pd.DataFrame(detailed_report)
detailed_report_df.to_csv('detailed_financial_report_passengers_only.csv', index=False)
print("✅ Zapisano: detailed_financial_report_passengers_only.csv")

# Porównanie z wersją z załogą (jeśli istnieje)
print("\n" + "=" * 70)
print("📊 PORÓWNANIE: Z ZAŁOGĄ vs BEZ ZAŁOGI")
print("=" * 70)

# Zakładamy że poprzednia wersja miała załogę z kosztem ~$10.21M
crew_cost_estimate = 10_210_000
previous_total = total_with_buffer + crew_cost_estimate + (crew_cost_estimate * SAFETY_BUFFER)

print(f"\nScenarusz Z załogą (poprzedni):")
print(f"   Całkowita kwota: ${previous_total:,.0f}")
print(f"\nScenarusz BEZ załogi (poprawiony):")
print(f"   Całkowita kwota: ${total_with_buffer:,.0f}")
print(f"\nRóżnica:")
print(f"   Oszczędność: ${previous_total - total_with_buffer:,.0f}")
print(f"   Procent redukcji: {((previous_total - total_with_buffer) / previous_total) * 100:.1f}%")

print("\n" + "=" * 70)
print("✅ KROK 4 ZAKOŃCZONY (WERSJA POPRAWIONA)!")
print("=" * 70)

print(f"\n🎯 KOŃCOWA REKOMENDACJA DLA UBEZPIECZALNI:")
print(f"   💰 Przygotować środki: ${total_with_buffer:,.0f}")
print(f"   📊 Czyli w przeliczeniu: ~${total_with_buffer / 1e6:.2f} miliona USD")
print(f"   🛡️ Zawiera 10% bufor bezpieczeństwa")
print(f"   📈 Średni koszt na osobę ubezpieczoną: ${total_with_buffer / total_insured:,.0f}")
print(f"   👥 Tylko pasażerowie (bez załogi)")

print("\n📝 UWAGA:")
print("   Kalkulacja obejmuje TYLKO pasażerów z datasetu Kaggle (train + test).")
print("   Załoga nie jest uwzględniona, ponieważ nie ma jej w danych.")

print("\n📁 ZAPISANE PLIKI:")
print("   • financial_report_passengers_only.csv")
print("   • detailed_financial_report_passengers_only.csv")
print("   • financial_analysis_passengers_only.png")

print("\n" + "=" * 70)
print("🎉 PROJEKT ZAKOŃCZONY SUKCESEM!")
print("=" * 70)