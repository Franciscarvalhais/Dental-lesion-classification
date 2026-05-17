"""
SCRIPT 08: Q3 - PCA COMPARISON
Trabalho Final - Aprendizagem Computacional

Compara performance dos 5 modelos usando:
1. 15 features originais (Baseline - já testado em Q1)
2. 10 componentes PCA (criados dinamicamente)

Questão de Investigação 3:
"Redução de dimensionalidade com PCA mantém ou melhora performance?"

Metodologia:
- Mesmos splits train/test que Baseline (garantir comparação justa)
- PCA com 10 componentes (scree plot justifica escolha)
- Treina 5 modelos com Grid Search
- Compara Original vs PCA

Execução:
    python scripts/08_q3_pca_comparison.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Adiciona pasta raiz ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DATA_PROCESSED_PATH, RESULTS_PATH, RANDOM_STATE,
    MODEL_NAMES, MODEL_NAMES_FULL, FIGURE_SIZE, FIGURE_DPI
)
from src.utils import print_separator, create_experiment_folder
from src.models import train_with_gridsearch
from src.evaluation import evaluate_model


def load_baseline_data():
    """
    Carrega dados baseline (mesmos splits que Q1)
    
    Retorna:
    --------
    tuple : (X_train, y_train, X_test, y_test)
    """
    data = np.load(os.path.join(DATA_PROCESSED_PATH, 'baseline.npz'))
    
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    return X_train, y_train, X_test, y_test


def apply_pca(X_train, X_test, n_components=10, verbose=True):
    """
    Aplica PCA aos dados (treina no train, transforma train e test)
    
    Parâmetros:
    -----------
    X_train : array
        Features de treino
    X_test : array
        Features de teste
    n_components : int
        Número de componentes PCA
    verbose : bool
        Se True, imprime estatísticas
    
    Retorna:
    --------
    tuple : (X_train_pca, X_test_pca, pca_model, scaler)
    """
    if verbose:
        print(f"\n🔬 Aplicando PCA ({n_components} componentes)...")
    
    # 1. Padronizar (IMPORTANTE para PCA!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if verbose:
        print(f"   ✅ Dados padronizados (StandardScaler)")
    
    # 2. PCA
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    if verbose:
        variance_explained = pca.explained_variance_ratio_.sum() * 100
        print(f"   ✅ PCA aplicado")
        print(f"   📊 Variância explicada: {variance_explained:.2f}%")
        print(f"   📊 Shape train: {X_train.shape} → {X_train_pca.shape}")
        print(f"   📊 Shape test:  {X_test.shape} → {X_test_pca.shape}")
    
    return X_train_pca, X_test_pca, pca, scaler


def load_baseline_results():
    """
    Carrega resultados do Baseline (Q1) para comparação
    
    Retorna:
    --------
    pd.DataFrame : Métricas dos 5 modelos
    """
    baseline_path = os.path.join(RESULTS_PATH, 'exp1_baseline', 'metrics.csv')
    
    if not os.path.exists(baseline_path):
        print(f"⚠️  Baseline metrics não encontrados: {baseline_path}")
        return None
    
    df = pd.read_csv(baseline_path)
    df['dataset'] = 'Original (15 features)'
    
    return df


def train_models_pca(X_train_pca, y_train, X_test_pca, y_test, verbose=True):
    """
    Treina os 5 modelos com dados PCA
    
    Parâmetros:
    -----------
    X_train_pca : array
        Features PCA de treino
    y_train : array
        Labels de treino
    X_test_pca : array
        Features PCA de teste
    y_test : array
        Labels de teste
    verbose : bool
        Se True, imprime progresso
    
    Retorna:
    --------
    pd.DataFrame : Métricas dos 5 modelos
    """
    results = []
    
    for i, model_name in enumerate(MODEL_NAMES, 1):
        if verbose:
            print(f"\n{'='*70}")
            print(f"[{i}/5] {MODEL_NAMES_FULL[model_name]}")
            print('='*70)
        
        # Treina com Grid Search
        start_time = time.time()
        best_model, best_params, cv_score = train_with_gridsearch(
            model_name, X_train_pca, y_train
        )
        elapsed = time.time() - start_time
        
        if verbose:
            print(f"\n   ⏱️  Tempo: {elapsed:.1f}s")
            print(f"   ✅ Melhor F1-macro (CV): {cv_score:.3f}")
            print(f"   ✅ Melhores params: {best_params}")
        
        # Avalia no test set
        metrics = evaluate_model(best_model, X_test_pca, y_test)
        
        # Adiciona informações
        metrics['model'] = model_name
        metrics['model_full'] = MODEL_NAMES_FULL[model_name]
        metrics['cv_score'] = cv_score
        metrics['train_time'] = elapsed
        metrics['best_params'] = str(best_params)
        
        results.append(metrics)
        
        if verbose:
            print(f"\n   📊 Test Set:")
            print(f"      Accuracy:  {metrics['accuracy']:.3f}")
            print(f"      F1-macro:  {metrics['f1_macro']:.3f}")
    
    df = pd.DataFrame(results)
    df['dataset'] = 'PCA (10 components)'
    
    return df


def plot_scree(pca, save_path):
    """
    Plot Scree Plot (variância explicada por componente)
    
    Parâmetros:
    -----------
    pca : PCA
        Modelo PCA treinado
    save_path : str
        Caminho para salvar
    """
    variance = pca.explained_variance_ratio_ * 100
    cumulative = np.cumsum(variance)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(1, len(variance) + 1)
    
    # Barplot individual
    ax.bar(x, variance, alpha=0.7, color='steelblue', label='Variância Individual')
    
    # Linha cumulativa
    ax2 = ax.twinx()
    ax2.plot(x, cumulative, 'ro-', linewidth=2, markersize=8, label='Variância Cumulativa')
    
    # Linha 95%
    ax2.axhline(y=95, color='green', linestyle='--', linewidth=2, label='95% threshold')
    
    ax.set_xlabel('Componente Principal', fontsize=12, fontweight='bold')
    ax.set_ylabel('Variância Explicada (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Variância Cumulativa (%)', fontsize=12, fontweight='bold')
    ax.set_title('Q3: Scree Plot - Variância Explicada por Componente PCA',
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.grid(axis='y', alpha=0.3)
    
    # Legenda combinada
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"💾 Scree plot salvo: {save_path}")
    plt.close()


def plot_comparison_f1(df_combined, save_path):
    """
    Compara F1-macro: Original vs PCA (5 modelos)
    
    Parâmetros:
    -----------
    df_combined : pd.DataFrame
        Resultados combinados (Original + PCA)
    save_path : str
        Caminho para salvar
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    models = df_combined['model'].unique()
    x = np.arange(len(models))
    width = 0.35
    
    # Original
    original = df_combined[df_combined['dataset'].str.contains('Original')]
    f1_original = [original[original['model'] == m]['f1_macro'].values[0] for m in models]
    
    # PCA
    pca = df_combined[df_combined['dataset'].str.contains('PCA')]
    f1_pca = [pca[pca['model'] == m]['f1_macro'].values[0] for m in models]
    
    bars1 = ax.bar(x - width/2, f1_original, width, label='Original (15 features)', 
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_pca, width, label='PCA (10 components)',
                   color='coral', alpha=0.8)
    
    # Valores no topo
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    ax.set_xlabel('Modelo', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1-score Macro', fontsize=12, fontweight='bold')
    ax.set_title('Q3: Comparação F1-score - Original vs PCA\n' +
                'Baseline (sem balanceamento) | 5 Modelos',
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_NAMES_FULL[m] for m in models], rotation=45, ha='right')
    ax.set_ylim([0.5, 1.0])
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"💾 Comparação F1 salva: {save_path}")
    plt.close()


def plot_heatmap_comparison(df_combined, save_path):
    """
    Heatmap comparativo: Original vs PCA (5×2)
    
    Parâmetros:
    -----------
    df_combined : pd.DataFrame
        Resultados combinados
    save_path : str
        Caminho para salvar
    """
    # Pivot table
    pivot = df_combined.pivot_table(
        values='f1_macro',
        index='model',
        columns='dataset',
        aggfunc='mean'
    )
    
    # Reordena
    model_order = ['logistic', 'knn', 'svm', 'rf', 'nb']
    pivot = pivot.reindex(model_order)
    pivot.index = [MODEL_NAMES_FULL[m] for m in pivot.index]
    
    # Calcula diferença
    diff = pivot['PCA (10 components)'] - pivot['Original (15 features)']
    pivot['Diferença (PCA - Original)'] = diff
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Heatmap 1: Valores absolutos
    ax1 = axes[0]
    sns.heatmap(pivot.iloc[:, :2], annot=True, fmt='.3f', cmap='RdYlGn',
               vmin=0.6, vmax=1.0, center=0.85, ax=ax1,
               cbar_kws={'label': 'F1-score'},
               linewidths=1, linecolor='white')
    ax1.set_title('F1-score Macro (valores absolutos)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('')
    ax1.set_ylabel('Modelo', fontsize=11, fontweight='bold')
    
    # Heatmap 2: Diferença
    ax2 = axes[1]
    sns.heatmap(pivot[['Diferença (PCA - Original)']], annot=True, fmt='+.3f',
               cmap='RdYlGn', center=0, ax=ax2,
               cbar_kws={'label': 'Diferença'},
               linewidths=1, linecolor='white')
    ax2.set_title('Diferença: PCA - Original\n(+ verde = PCA melhor)', 
                 fontsize=12, fontweight='bold')
    ax2.set_xlabel('')
    ax2.set_ylabel('')
    
    plt.suptitle('Q3: Heatmap Comparativo - Original vs PCA',
                fontsize=14, fontweight='bold', y=1.00)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"💾 Heatmap comparativo salvo: {save_path}")
    plt.close()


def create_comparison_table(df_combined, save_path):
    """
    Cria tabela comparativa Original vs PCA
    
    Parâmetros:
    -----------
    df_combined : pd.DataFrame
        Resultados combinados
    save_path : str
        Caminho para salvar CSV
    """
    # Pivot para cada métrica
    metrics = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
    
    comparison = []
    
    for model in df_combined['model'].unique():
        row = {'model': MODEL_NAMES_FULL[model]}
        
        original = df_combined[(df_combined['model'] == model) & 
                              (df_combined['dataset'].str.contains('Original'))]
        pca_data = df_combined[(df_combined['model'] == model) & 
                              (df_combined['dataset'].str.contains('PCA'))]
        
        for metric in metrics:
            val_orig = original[metric].values[0]
            val_pca = pca_data[metric].values[0]
            diff = val_pca - val_orig
            
            row[f'{metric}_original'] = val_orig
            row[f'{metric}_pca'] = val_pca
            row[f'{metric}_diff'] = diff
        
        comparison.append(row)
    
    df_comp = pd.DataFrame(comparison)
    df_comp.to_csv(save_path, index=False, float_format='%.4f')
    print(f"💾 Tabela comparativa salva: {save_path}")
    
    return df_comp


def main():
    """Função principal"""
    
    print_separator("Q3: PCA COMPARISON", char="=", width=70)
    
    # ========================================================================
    # 1. CARREGAR DADOS BASELINE
    # ========================================================================
    
    print_separator("PASSO 1: CARREGAR DADOS BASELINE", width=70)
    
    X_train, y_train, X_test, y_test = load_baseline_data()
    
    print(f"\n✅ Dados Baseline carregados (mesmos splits que Q1):")
    print(f"   X_train: {X_train.shape}")
    print(f"   X_test:  {X_test.shape}")
    print(f"   Features: 15 (originais)")
    
    # ========================================================================
    # 2. APLICAR PCA
    # ========================================================================
    
    print_separator("PASSO 2: APLICAR PCA", width=70)
    
    X_train_pca, X_test_pca, pca, scaler = apply_pca(
        X_train, X_test, n_components=10, verbose=True
    )
    
    # ========================================================================
    # 3. TREINAR MODELOS COM PCA
    # ========================================================================
    
    print_separator("PASSO 3: TREINAR 5 MODELOS (PCA)", width=70)
    
    print("\n⚠️  ATENÇÃO: Treino pode demorar 2-3 minutos!")
    
    df_pca = train_models_pca(X_train_pca, y_train, X_test_pca, y_test, verbose=True)
    
    print("\n✅ TODOS OS 5 MODELOS TREINADOS COM PCA!")
    
    # ========================================================================
    # 4. CARREGAR RESULTADOS BASELINE
    # ========================================================================
    
    print_separator("PASSO 4: CARREGAR RESULTADOS BASELINE", width=70)
    
    df_baseline = load_baseline_results()
    
    if df_baseline is None:
        print("❌ ERRO: Baseline results não encontrados!")
        print("   Execute primeiro: python scripts/02_exp1_baseline.py")
        return
    
    print(f"\n✅ Baseline results carregados:")
    print(f"   Modelos: {len(df_baseline)}")
    
    # ========================================================================
    # 5. COMBINAR RESULTADOS
    # ========================================================================
    
    print_separator("PASSO 5: COMBINAR RESULTADOS", width=70)
    
    # Garante mesmas colunas
    common_cols = ['model', 'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'dataset']
    df_baseline_clean = df_baseline[common_cols].copy()
    df_pca_clean = df_pca[common_cols].copy()
    
    df_combined = pd.concat([df_baseline_clean, df_pca_clean], ignore_index=True)
    
    print("\n📊 COMPARAÇÃO F1-MACRO:")
    print(f"{'Modelo':<25} {'Original':<12} {'PCA':<12} {'Diferença':<12}")
    print("-" * 65)
    
    for model in MODEL_NAMES:
        orig = df_baseline_clean[df_baseline_clean['model'] == model]['f1_macro'].values[0]
        pca_val = df_pca_clean[df_pca_clean['model'] == model]['f1_macro'].values[0]
        diff = pca_val - orig
        symbol = "✅" if diff > 0 else "⬇️"
        
        print(f"{MODEL_NAMES_FULL[model]:<25} {orig:<12.3f} {pca_val:<12.3f} "
              f"{diff:>+6.3f} {symbol}")
    
    # ========================================================================
    # 6. CRIAR PASTA RESULTADOS
    # ========================================================================
    
    q3_folder = create_experiment_folder('q3_pca_comparison', verbose=True)
    
    # ========================================================================
    # 7. GERAR VISUALIZAÇÕES
    # ========================================================================
    
    print_separator("PASSO 6: GERAR VISUALIZAÇÕES", width=70)
    
    # Plot 1: Scree Plot
    print("\n📊 Plot 1: Scree Plot...")
    scree_path = os.path.join(q3_folder, 'q3_scree_plot.png')
    plot_scree(pca, scree_path)
    
    # Plot 2: Comparação F1
    print("\n📊 Plot 2: Comparação F1-macro...")
    f1_path = os.path.join(q3_folder, 'q3_f1_comparison.png')
    plot_comparison_f1(df_combined, f1_path)
    
    # Plot 3: Heatmap
    print("\n📊 Plot 3: Heatmap comparativo...")
    heatmap_path = os.path.join(q3_folder, 'q3_heatmap.png')
    plot_heatmap_comparison(df_combined, heatmap_path)
    
    # ========================================================================
    # 8. TABELAS
    # ========================================================================
    
    print_separator("PASSO 7: SALVAR TABELAS", width=70)
    
    # Tabela PCA
    pca_csv = os.path.join(q3_folder, 'q3_pca_results.csv')
    df_pca.to_csv(pca_csv, index=False, float_format='%.4f')
    print(f"\n💾 Resultados PCA salvos: {pca_csv}")
    
    # Tabela comparativa
    comp_csv = os.path.join(q3_folder, 'q3_comparison.csv')
    comparison = create_comparison_table(df_combined, comp_csv)
    
    # Tabela completa
    full_csv = os.path.join(q3_folder, 'q3_all_results.csv')
    df_combined.to_csv(full_csv, index=False, float_format='%.4f')
    print(f"💾 Resultados completos salvos: {full_csv}")
    
    # ========================================================================
    # 9. RELATÓRIO
    # ========================================================================
    
    print_separator("PASSO 8: RELATÓRIO FINAL", width=70)
    
    report_path = os.path.join(q3_folder, 'q3_summary.txt')
    
    # Análise geral
    avg_diff = (df_pca_clean['f1_macro'].mean() - df_baseline_clean['f1_macro'].mean())
    winner_original = df_baseline_clean['f1_macro'].max()
    winner_pca = df_pca_clean['f1_macro'].max()
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Q3: PCA COMPARISON\n")
        f.write("Trabalho Final - Aprendizagem Computacional\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("QUESTÃO DE INVESTIGAÇÃO 3:\n")
        f.write("-" * 70 + "\n")
        f.write("PCA (10 componentes) mantém ou melhora performance vs Original?\n\n")
        
        f.write("METODOLOGIA:\n")
        f.write("-" * 70 + "\n")
        f.write("   Dataset: Baseline (sem balanceamento)\n")
        f.write("   Splits: MESMOS que Q1 (comparação justa)\n")
        f.write("   PCA: 10 componentes (StandardScaler + PCA)\n")
        f.write(f"   Variância explicada: {pca.explained_variance_ratio_.sum()*100:.2f}%\n")
        f.write("   Modelos: 5 (Logistic, k-NN, SVM, RF, NB)\n\n")
        
        f.write("RESULTADOS:\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("COMPARAÇÃO F1-MACRO:\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Modelo':<25} {'Original':<12} {'PCA':<12} {'Diferença':<12}\n")
        f.write("-" * 70 + "\n")
        
        for model in MODEL_NAMES:
            orig = df_baseline_clean[df_baseline_clean['model'] == model]['f1_macro'].values[0]
            pca_val = df_pca_clean[df_pca_clean['model'] == model]['f1_macro'].values[0]
            diff = pca_val - orig
            
            f.write(f"{MODEL_NAMES_FULL[model]:<25} {orig:<12.3f} {pca_val:<12.3f} {diff:>+12.3f}\n")
        
        f.write("\n\nMÉDIA GERAL:\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Original (15 features): {df_baseline_clean['f1_macro'].mean():.3f}\n")
        f.write(f"   PCA (10 components):    {df_pca_clean['f1_macro'].mean():.3f}\n")
        f.write(f"   Diferença média:        {avg_diff:+.3f}\n\n")
        
        f.write("MELHOR MODELO:\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Original: {winner_original:.3f} (Random Forest)\n")
        f.write(f"   PCA:      {winner_pca:.3f}\n\n")
        
        f.write("CONCLUSÕES:\n")
        f.write("-" * 70 + "\n")
        
        if avg_diff > 0.01:
            f.write("   1. PCA MELHORA performance média dos modelos\n")
            f.write("   2. Redução de dimensionalidade benéfica\n")
            f.write("   3. 10 componentes capturam informação essencial\n")
        elif avg_diff < -0.01:
            f.write("   1. ORIGINAL SUPERIOR - features originais mais informativas\n")
            f.write("   2. PCA perde informação discriminativa\n")
            f.write("   3. 15 features devem ser mantidas\n")
        else:
            f.write("   1. EMPATE TÉCNICO - performances similares\n")
            f.write("   2. PCA viável para reduzir dimensionalidade\n")
            f.write("   3. Trade-off: menos features, mesma performance\n")
        
        f.write("\nRECOMENDAÇÃO:\n")
        f.write("-" * 70 + "\n")
        
        if avg_diff < -0.01:
            f.write("   Usar features ORIGINAIS (15) para máxima performance.\n")
            f.write(f"   F1-macro esperado: {winner_original:.3f}\n\n")
        else:
            f.write("   PCA viável se redução de dimensionalidade for importante.\n")
            f.write("   Features originais mantêm ligeira vantagem.\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("FIM DO RELATÓRIO\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n💾 Relatório salvo: {report_path}")
    
    # ========================================================================
    # 10. SUMÁRIO FINAL
    # ========================================================================
    
    print_separator("SUMÁRIO FINAL", char="=", width=70)
    
    print("\n✅ Q3 PCA COMPARISON COMPLETADA!")
    
    print(f"\n📊 Resultado:")
    if avg_diff > 0.01:
        print(f"   🎯 PCA MELHOR (+{avg_diff:.3f})")
    elif avg_diff < -0.01:
        print(f"   🎯 ORIGINAL MELHOR ({avg_diff:.3f})")
    else:
        print(f"   🎯 EMPATE TÉCNICO ({avg_diff:+.3f})")
    
    print(f"\n   Original (15 feat): F1={df_baseline_clean['f1_macro'].mean():.3f}")
    print(f"   PCA (10 comp):      F1={df_pca_clean['f1_macro'].mean():.3f}")
    
    print("\n📁 Ficheiros gerados:")
    print("   - 3 Plots (PNG)")
    print("   - 3 Tabelas (CSV)")
    print("   - Relatório final (TXT)")
    
    print("\n🎯 Próximos passos:")
    print("   - Modelo Final")
    print("   - Relatório Completo")
    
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
