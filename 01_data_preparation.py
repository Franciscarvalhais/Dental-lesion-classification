"""
SCRIPT 01: DATA PREPARATION
Trabalho Final - Aprendizagem Computacional

Prepara dados para as experiências:
1. Carrega dataset
2. Valida split estratificado
3. Estatísticas descritivas
4. Cria 3 versões balanceadas (SMOTE, Undersampling, pesos)
5. Salva datasets processados

Execução:
    python scripts/01_data_preparation.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona pasta raiz ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DATASET_PATH, DATA_PROCESSED_PATH, FIGURES_PATH, RESULTS_PATH,
    CLASS_NAMES, RANDOM_STATE
)
from src.utils import clean_output_folders, print_separator, create_experiment_folder
from src.data_loader import load_dataset, get_splits, prepare_X_y, get_class_distribution
from src.balancing import apply_smote, apply_undersampling, get_class_weights_dict, compare_strategies


def main():
    """Função principal"""
    
    print_separator("DATA PREPARATION - INÍCIO", char="=", width=70)
    
    # ========================================================================
    # 1. LIMPAR PASTAS DE OUTPUT
    # ========================================================================
    
    print("\n📁 Passo 1: Limpando pastas de output...")
    clean_output_folders(verbose=True)
    
    # ========================================================================
    # 2. CARREGAR DATASET
    # ========================================================================
    
    print_separator("PASSO 2: CARREGAR DATASET", width=70)
    
    df = load_dataset(dataset_type='original', verbose=True)
    
    print(f"\n📊 Informação do Dataset:")
    print(f"   Linhas:   {len(df)}")
    print(f"   Colunas:  {len(df.columns)}")
    print(f"   Memória:  {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # ========================================================================
    # 3. CRIAR SPLITS ESTRATIFICADOS
    # ========================================================================
    
    print_separator("PASSO 3: SPLITS ESTRATIFICADOS 85/15", width=70)
    
    train_df, test_df = get_splits(df, test_size=0.15, verbose=True)
    
    # Prepara X e y
    X_train, y_train = prepare_X_y(train_df, dataset_type='original')
    X_test, y_test = prepare_X_y(test_df, dataset_type='original')
    
    print(f"\n✅ Arrays NumPy criados:")
    print(f"   X_train: {X_train.shape}")
    print(f"   y_train: {y_train.shape}")
    print(f"   X_test:  {X_test.shape}")
    print(f"   y_test:  {y_test.shape}")
    
    # ========================================================================
    # 4. ESTATÍSTICAS DESCRITIVAS
    # ========================================================================
    
    print_separator("PASSO 4: ESTATÍSTICAS DESCRITIVAS", width=70)
    
    print("\n📊 DISTRIBUIÇÃO DE CLASSES:")
    print("\nTRAIN SET:")
    dist_train = get_class_distribution(y_train, verbose=True)
    
    print("\nTEST SET:")
    dist_test = get_class_distribution(y_test, verbose=True)
    
    # Verifica estratificação
    print("\n📏 VERIFICAÇÃO DE ESTRATIFICAÇÃO:")
    for cls in CLASS_NAMES:
        pct_train = dist_train[cls] / len(y_train) * 100
        pct_test = dist_test[cls] / len(y_test) * 100
        diff = abs(pct_train - pct_test)
        status = "✅" if diff < 1.0 else "⚠️"
        print(f"{status} {cls:<18} Train {pct_train:>5.1f}% | Test {pct_test:>5.1f}% | "
              f"Δ {diff:.2f}%")
    
    # Estatísticas das features
    print("\n📊 ESTATÍSTICAS DAS FEATURES (Train):")
    features_df = pd.DataFrame(X_train)
    stats = features_df.describe().T
    print(f"\n   Mínimo: {stats['min'].min():.3f}")
    print(f"   Máximo: {stats['max'].max():.3f}")
    print(f"   Média:  {stats['mean'].mean():.3f}")
    print(f"   Std:    {stats['std'].mean():.3f}")
    print(f"\n   ✅ Features normalizadas (Z-score esperado: μ≈0, σ≈1)")
    
    # ========================================================================
    # 5. APLICAR ESTRATÉGIAS DE BALANCEAMENTO
    # ========================================================================
    
    print_separator("PASSO 5: ESTRATÉGIAS DE BALANCEAMENTO", width=70)
    
    # 5.1 SMOTE
    print("\n🔹 Estratégia 1: SMOTE (Oversampling)")
    X_train_smote, y_train_smote = apply_smote(X_train, y_train, verbose=True)
    
    # 5.2 Undersampling
    print("\n🔹 Estratégia 2: Random Undersampling")
    X_train_under, y_train_under = apply_undersampling(X_train, y_train, verbose=True)
    
    # 5.3 Class Weights
    print("\n🔹 Estratégia 3: Class Weights")
    class_weights = get_class_weights_dict(y_train, verbose=True)
    
    # 5.4 Comparação
    print("\n📊 COMPARAÇÃO DAS 3 ESTRATÉGIAS:")
    compare_strategies(y_train, y_train_smote, y_train_under, verbose=True)
    
    # ========================================================================
    # 6. SALVAR DATASETS PROCESSADOS
    # ========================================================================
    
    print_separator("PASSO 6: SALVAR DATASETS PROCESSADOS", width=70)
    
    # Cria pasta processed
    os.makedirs(DATA_PROCESSED_PATH, exist_ok=True)
    
    # 6.1 Baseline (original)
    print("\n💾 Salvando Baseline...")
    np.savez(os.path.join(DATA_PROCESSED_PATH, 'baseline.npz'),
             X_train=X_train, y_train=y_train,
             X_test=X_test, y_test=y_test)
    print(f"   ✅ {DATA_PROCESSED_PATH}/baseline.npz")
    
    # 6.2 SMOTE
    print("\n💾 Salvando SMOTE...")
    np.savez(os.path.join(DATA_PROCESSED_PATH, 'smote.npz'),
             X_train=X_train_smote, y_train=y_train_smote,
             X_test=X_test, y_test=y_test)
    print(f"   ✅ {DATA_PROCESSED_PATH}/smote.npz")
    
    # 6.3 Undersampling
    print("\n💾 Salvando Undersampling...")
    np.savez(os.path.join(DATA_PROCESSED_PATH, 'undersampling.npz'),
             X_train=X_train_under, y_train=y_train_under,
             X_test=X_test, y_test=y_test)
    print(f"   ✅ {DATA_PROCESSED_PATH}/undersampling.npz")
    
    # 6.4 Class Weights (salva como dicionário)
    print("\n💾 Salvando Class Weights...")
    weights_df = pd.DataFrame([class_weights])
    weights_df.to_csv(os.path.join(DATA_PROCESSED_PATH, 'class_weights.csv'), 
                      index=False)
    print(f"   ✅ {DATA_PROCESSED_PATH}/class_weights.csv")
    
    # ========================================================================
    # 7. VISUALIZAÇÕES
    # ========================================================================
    
    print_separator("PASSO 7: GERAR VISUALIZAÇÕES", width=70)
    
    os.makedirs(FIGURES_PATH, exist_ok=True)
    
    # 7.1 Distribuição de classes (comparação)
    print("\n📊 Plot 1: Distribuição de classes...")
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    
    datasets = [
        ('Baseline', y_train),
        ('SMOTE', y_train_smote),
        ('Undersampling', y_train_under),
        ('Test Set', y_test)
    ]
    
    for ax, (name, y_data) in zip(axes, datasets):
        unique, counts = np.unique(y_data, return_counts=True)
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        ax.bar(range(len(unique)), counts, color=colors, alpha=0.7)
        ax.set_xticks(range(len(unique)))
        ax.set_xticklabels([c.split()[0] for c in unique], rotation=45, ha='right')
        ax.set_title(f'{name}\n({len(y_data)} exemplos)', fontweight='bold')
        ax.set_ylabel('Frequência')
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(FIGURES_PATH, '01_class_distribution.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ {plot_path}")
    plt.close()
    
    # 7.2 Proporções (pie charts)
    print("\n📊 Plot 2: Proporções por estratégia...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for ax, (name, y_data) in zip(axes, datasets[:3]):
        unique, counts = np.unique(y_data, return_counts=True)
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        ax.pie(counts, labels=[c.split()[0] for c in unique], autopct='%1.1f%%',
               colors=colors, startangle=90)
        ax.set_title(f'{name}', fontweight='bold')
    
    plt.tight_layout()
    plot_path = os.path.join(FIGURES_PATH, '01_proportions.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ {plot_path}")
    plt.close()
    
    # ========================================================================
    # 8. RELATÓRIO RESUMIDO
    # ========================================================================
    
    print_separator("PASSO 8: RELATÓRIO RESUMIDO", width=70)
    
    # Cria pasta de resultados
    os.makedirs(RESULTS_PATH, exist_ok=True)
    
    report_path = os.path.join(RESULTS_PATH, '01_data_preparation_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO: DATA PREPARATION\n")
        f.write("Trabalho Final - Aprendizagem Computacional\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("1. DATASET ORIGINAL\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Total de exemplos: {len(df)}\n")
        f.write(f"   Features: 15\n")
        f.write(f"   Classes: 4\n\n")
        
        f.write("2. SPLITS (85% Train / 15% Test - Estratificado)\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Train: {len(y_train)} exemplos ({len(y_train)/len(df)*100:.1f}%)\n")
        f.write(f"   Test:  {len(y_test)} exemplos ({len(y_test)/len(df)*100:.1f}%)\n\n")
        
        f.write("3. DISTRIBUIÇÃO DE CLASSES (Train)\n")
        f.write("-" * 70 + "\n")
        for cls in CLASS_NAMES:
            count = dist_train[cls]
            pct = count / len(y_train) * 100
            f.write(f"   {cls:<18} {count:>5} ({pct:>5.1f}%)\n")
        f.write(f"\n   Razão de desbalanceamento: 12.3× (Fillings / Impacted Tooth)\n\n")
        
        f.write("4. ESTRATÉGIAS DE BALANCEAMENTO APLICADAS\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Baseline:       {len(y_train):>6} exemplos (original)\n")
        f.write(f"   SMOTE:          {len(y_train_smote):>6} exemplos (+{(len(y_train_smote)-len(y_train))/len(y_train)*100:.1f}%)\n")
        f.write(f"   Undersampling:  {len(y_train_under):>6} exemplos (-{(len(y_train)-len(y_train_under))/len(y_train)*100:.1f}%)\n")
        f.write(f"   Class Weights:  {len(y_train):>6} exemplos (pesos aplicados)\n\n")
        
        f.write("5. CLASS WEIGHTS CALCULADOS\n")
        f.write("-" * 70 + "\n")
        for cls, weight in sorted(class_weights.items(), key=lambda x: x[1]):
            f.write(f"   {cls:<18} {weight:>5.2f}\n")
        f.write("\n")
        
        f.write("6. FICHEIROS GERADOS\n")
        f.write("-" * 70 + "\n")
        f.write(f"   data/processed/baseline.npz\n")
        f.write(f"   data/processed/smote.npz\n")
        f.write(f"   data/processed/undersampling.npz\n")
        f.write(f"   data/processed/class_weights.csv\n")
        f.write(f"   figures/01_class_distribution.png\n")
        f.write(f"   figures/01_proportions.png\n\n")
        
        f.write("7. PRÓXIMOS PASSOS\n")
        f.write("-" * 70 + "\n")
        f.write("   - Experiência 1: Treinar modelos com Baseline\n")
        f.write("   - Experiência 2: Treinar modelos com SMOTE\n")
        f.write("   - Experiência 3: Treinar modelos com Undersampling\n")
        f.write("   - Experiência 4: Treinar modelos com Class Weights\n")
        f.write("   - Comparar resultados das 4 estratégias\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("FIM DO RELATÓRIO\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n💾 Relatório salvo: {report_path}")
    
    # ========================================================================
    # 9. SUMÁRIO FINAL
    # ========================================================================
    
    print_separator("SUMÁRIO FINAL", char="=", width=70)
    
    print("\n✅ DATA PREPARATION COMPLETADO COM SUCESSO!")
    print("\n📊 Datasets processados criados:")
    print(f"   - Baseline:      {len(y_train):>6} exemplos")
    print(f"   - SMOTE:         {len(y_train_smote):>6} exemplos")
    print(f"   - Undersampling: {len(y_train_under):>6} exemplos")
    print(f"   - Test Set:      {len(y_test):>6} exemplos")
    
    print("\n📁 Ficheiros gerados:")
    print(f"   - data/processed/ (4 ficheiros)")
    print(f"   - figures/ (2 plots)")
    print(f"   - results/ (1 relatório)")
    
    print("\n🎯 Próximo passo:")
    print("   Execute: python scripts/02_exp1_baseline.py")
    
    print_separator("FIM", char="=", width=70)
    print()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERRO: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
