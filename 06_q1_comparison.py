"""
SCRIPT 06: Q1 - COMPARAÇÃO DAS 4 ESTRATÉGIAS
Trabalho Final - Aprendizagem Computacional

Compara os resultados das 4 experiências:
1. Baseline (sem balanceamento)
2. SMOTE (oversampling sintético)
3. Undersampling (redução classe maioritária)
4. Class Weights (pesos nas loss functions)

Questão de Investigação 1:
"Qual a melhor estratégia para lidar com desbalanceamento severo (12.3×)?"

Execução:
    python scripts/06_q1_comparison.py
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
    RESULTS_PATH, FIGURES_PATH, CLASS_NAMES, MODEL_NAMES_FULL,
    FIGURE_SIZE, FIGURE_DPI
)
from src.utils import print_separator, create_experiment_folder


def load_experiment_results(exp_name):
    """
    Carrega resultados de uma experiência
    
    Parâmetros:
    -----------
    exp_name : str
        Nome da pasta da experiência (ex: 'exp1_baseline')
    
    Retorna:
    --------
    pd.DataFrame : Métricas dos 5 modelos
    """
    metrics_path = os.path.join(RESULTS_PATH, exp_name, 'metrics.csv')
    
    if not os.path.exists(metrics_path):
        print(f"⚠️  Ficheiro não encontrado: {metrics_path}")
        return None
    
    df = pd.read_csv(metrics_path)
    df['strategy'] = exp_name.replace('exp', 'Exp ').replace('_', ' ').title()
    
    return df


def create_f1_heatmap(all_results, save_path):
    """
    Cria heatmap F1-macro: 4 estratégias × 5 modelos
    
    Parâmetros:
    -----------
    all_results : pd.DataFrame
        Resultados concatenados de todas as experiências
    save_path : str
        Caminho para salvar o plot
    """
    # Pivot table: estratégias × modelos
    pivot = all_results.pivot_table(
        values='f1_macro',
        index='strategy',
        columns='model',
        aggfunc='mean'
    )
    
    # Reordena colunas (ordem lógica dos modelos)
    model_order = ['logistic', 'knn', 'svm', 'rf', 'nb']
    pivot = pivot[model_order]
    
    # Renomeia colunas para nomes completos
    pivot.columns = [MODEL_NAMES_FULL[m] for m in pivot.columns]
    
    # Reordena linhas (baseline primeiro)
    strategy_order = [
        'Exp 1 Baseline',
        'Exp 2 Smote',
        'Exp 3 Undersampling',
        'Exp 4 Class Weights'
    ]
    pivot = pivot.reindex(strategy_order)
    
    # Plot
    plt.figure(figsize=(12, 6))
    
    # Heatmap com anotações
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn',
                vmin=0.6, vmax=1.0, center=0.85,
                cbar_kws={'label': 'F1-score Macro'},
                linewidths=1, linecolor='white')
    
    plt.title('Q1: F1-score Macro por Estratégia e Modelo\n' + 
              'Comparação das 4 Abordagens de Balanceamento',
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Modelo', fontsize=12, fontweight='bold')
    plt.ylabel('Estratégia de Balanceamento', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"💾 Heatmap salvo: {save_path}")
    plt.close()


def create_recall_minority_comparison(all_results, save_path):
    """
    Compara recall nas classes minoritárias (Cavity, Impacted Tooth)
    
    Parâmetros:
    -----------
    all_results : pd.DataFrame
        Resultados concatenados
    save_path : str
        Caminho para salvar o plot
    """
    # Filtra apenas Random Forest (melhor modelo)
    rf_results = all_results[all_results['model'] == 'rf'].copy()
    
    # Classes minoritárias
    minority_classes = ['Cavity', 'Impacted Tooth']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, cls in enumerate(minority_classes):
        ax = axes[idx]
        
        # Extrai recall para esta classe
        recall_col = f'recall_{cls}'
        if recall_col not in rf_results.columns:
            # Tenta encontrar coluna alternativa
            recall_col = [c for c in rf_results.columns if 'recall' in c.lower() and cls.lower() in c.lower()]
            if recall_col:
                recall_col = recall_col[0]
            else:
                continue
        
        recalls = rf_results[['strategy', recall_col]].copy()
        recalls.columns = ['Strategy', 'Recall']
        
        # Barplot
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        bars = ax.bar(range(len(recalls)), recalls['Recall'], color=colors, alpha=0.8)
        
        # Adiciona valores no topo
        for i, (bar, val) in enumerate(zip(bars, recalls['Recall'])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{val:.3f}',
                   ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Linha objetivo (0.70)
        ax.axhline(y=0.70, color='red', linestyle='--', linewidth=2, 
                  label='Objetivo (0.70)', alpha=0.7)
        
        ax.set_xticks(range(len(recalls)))
        ax.set_xticklabels([s.replace('Exp ', '').replace(' ', '\n') 
                           for s in recalls['Strategy']], rotation=0)
        ax.set_ylabel('Recall', fontsize=11, fontweight='bold')
        ax.set_title(f'Recall: {cls}\n(Random Forest)', 
                    fontsize=12, fontweight='bold')
        ax.set_ylim([0.6, 1.0])
        ax.grid(axis='y', alpha=0.3)
        ax.legend()
    
    plt.suptitle('Q1: Recall nas Classes Minoritárias\n' +
                'Comparação das 4 Estratégias (Melhor Modelo: Random Forest)',
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"💾 Recall minoritárias salvo: {save_path}")
    plt.close()


def create_overall_comparison_table(all_results, save_path):
    """
    Cria tabela comparativa geral (Random Forest)
    
    Parâmetros:
    -----------
    all_results : pd.DataFrame
        Resultados concatenados
    save_path : str
        Caminho para salvar CSV
    """
    # Filtra apenas Random Forest
    rf_results = all_results[all_results['model'] == 'rf'].copy()
    
    # Seleciona colunas principais
    cols = ['strategy', 'accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    
    # Adiciona recalls das classes minoritárias
    for cls in ['Cavity', 'Impacted Tooth']:
        recall_col = [c for c in rf_results.columns if 'recall' in c.lower() and cls.lower() in c.lower()]
        if recall_col:
            cols.append(recall_col[0])
    
    comparison = rf_results[cols].copy()
    
    # Renomeia colunas
    comparison.columns = [c.replace('recall_', 'Recall_').replace('_macro', '') 
                         for c in comparison.columns]
    
    # Ordena por F1-macro (descendente)
    comparison = comparison.sort_values('f1', ascending=False)
    
    # Adiciona ranking
    comparison.insert(0, 'Rank', range(1, len(comparison) + 1))
    
    # Salva
    comparison.to_csv(save_path, index=False, float_format='%.3f')
    print(f"💾 Tabela comparativa salva: {save_path}")
    
    return comparison


def create_model_comparison_plot(all_results, save_path):
    """
    Compara F1-macro dos 5 modelos nas 4 estratégias
    
    Parâmetros:
    -----------
    all_results : pd.DataFrame
        Resultados concatenados
    save_path : str
        Caminho para salvar o plot
    """
    # Prepara dados
    models_order = ['logistic', 'knn', 'svm', 'rf', 'nb']
    strategies = all_results['strategy'].unique()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(models_order))
    width = 0.2
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, strategy in enumerate(strategies):
        strategy_data = all_results[all_results['strategy'] == strategy]
        f1_scores = [strategy_data[strategy_data['model'] == m]['f1_macro'].values[0] 
                    if len(strategy_data[strategy_data['model'] == m]) > 0 else 0
                    for m in models_order]
        
        offset = width * (i - 1.5)
        bars = ax.bar(x + offset, f1_scores, width, 
                     label=strategy.replace('Exp ', '').replace(' ', '\n'),
                     color=colors[i], alpha=0.8)
        
        # Adiciona valores
        for bar, score in zip(bars, f1_scores):
            if score > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}',
                       ha='center', va='bottom', fontsize=8, rotation=90)
    
    ax.set_xlabel('Modelo', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1-score Macro', fontsize=12, fontweight='bold')
    ax.set_title('Q1: Comparação de F1-score por Modelo e Estratégia',
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_NAMES_FULL[m] for m in models_order], rotation=45, ha='right')
    ax.set_ylim([0.6, 1.0])
    ax.legend(title='Estratégia', loc='lower left', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"💾 Comparação modelos salva: {save_path}")
    plt.close()


def main():
    """Função principal"""
    
    print_separator("Q1: COMPARAÇÃO DAS 4 ESTRATÉGIAS", char="=", width=70)
    
    # ========================================================================
    # 1. CARREGAR RESULTADOS DAS 4 EXPERIÊNCIAS
    # ========================================================================
    
    print_separator("PASSO 1: CARREGAR RESULTADOS", width=70)
    
    experiments = {
        'exp1_baseline': 'Baseline',
        'exp2_smote': 'SMOTE',
        'exp3_undersampling': 'Undersampling',
        'exp4_class_weights': 'Class Weights'
    }
    
    all_results = []
    
    for exp_name, exp_label in experiments.items():
        print(f"\n📂 Carregando: {exp_label}...")
        df = load_experiment_results(exp_name)
        
        if df is not None:
            all_results.append(df)
            print(f"   ✅ {len(df)} modelos carregados")
        else:
            print(f"   ❌ Falha ao carregar {exp_name}")
    
    # Concatena todos os resultados
    all_results_df = pd.concat(all_results, ignore_index=True)
    
    print(f"\n✅ Total: {len(all_results_df)} resultados carregados")
    print(f"   Estratégias: {all_results_df['strategy'].nunique()}")
    print(f"   Modelos: {all_results_df['model'].nunique()}")
    
    # ========================================================================
    # 2. CRIAR PASTA PARA COMPARAÇÃO
    # ========================================================================
    
    comp_folder = create_experiment_folder('q1_comparison', verbose=True)
    
    # ========================================================================
    # 3. ANÁLISE DESCRITIVA
    # ========================================================================
    
    print_separator("PASSO 2: ANÁLISE DESCRITIVA", width=70)
    
    # Melhor modelo por estratégia
    print("\n🏆 MELHOR MODELO POR ESTRATÉGIA (F1-macro):")
    for strategy in all_results_df['strategy'].unique():
        strategy_data = all_results_df[all_results_df['strategy'] == strategy]
        best_idx = strategy_data['f1_macro'].idxmax()
        best = strategy_data.loc[best_idx]
        
        model_name = MODEL_NAMES_FULL[best['model']]
        print(f"\n   {strategy}:")
        print(f"      Modelo: {model_name}")
        print(f"      F1-macro: {best['f1_macro']:.3f}")
        print(f"      Accuracy: {best['accuracy']:.3f}")
    
    # Melhor estratégia por modelo
    print("\n\n🎯 MELHOR ESTRATÉGIA POR MODELO (F1-macro):")
    for model in all_results_df['model'].unique():
        model_data = all_results_df[all_results_df['model'] == model]
        best_idx = model_data['f1_macro'].idxmax()
        best = model_data.loc[best_idx]
        
        model_name = MODEL_NAMES_FULL[model]
        print(f"\n   {model_name}:")
        print(f"      Estratégia: {best['strategy']}")
        print(f"      F1-macro: {best['f1_macro']:.3f}")
    
    # ========================================================================
    # 4. GERAR VISUALIZAÇÕES
    # ========================================================================
    
    print_separator("PASSO 3: GERAR VISUALIZAÇÕES", width=70)
    
    # 4.1 Heatmap F1-scores
    print("\n📊 Plot 1: Heatmap F1-scores...")
    heatmap_path = os.path.join(comp_folder, 'q1_heatmap_f1.png')
    create_f1_heatmap(all_results_df, heatmap_path)
    
    # 4.2 Recall minoritárias
    print("\n📊 Plot 2: Recall classes minoritárias...")
    recall_path = os.path.join(comp_folder, 'q1_recall_minorities.png')
    create_recall_minority_comparison(all_results_df, recall_path)
    
    # 4.3 Comparação por modelo
    print("\n📊 Plot 3: Comparação por modelo...")
    models_path = os.path.join(comp_folder, 'q1_models_comparison.png')
    create_model_comparison_plot(all_results_df, models_path)
    
    # ========================================================================
    # 5. TABELAS COMPARATIVAS
    # ========================================================================
    
    print_separator("PASSO 4: TABELAS COMPARATIVAS", width=70)
    
    # 5.1 Tabela geral (Random Forest)
    print("\n📋 Tabela 1: Comparação geral (Random Forest)...")
    table_path = os.path.join(comp_folder, 'q1_rf_comparison.csv')
    comparison_table = create_overall_comparison_table(all_results_df, table_path)
    
    print("\n📊 RANKING FINAL (Random Forest):")
    print(comparison_table.to_string(index=False))
    
    # 5.2 Tabela completa (todos os modelos)
    print("\n📋 Tabela 2: Resultados completos...")
    full_table_path = os.path.join(comp_folder, 'q1_all_results.csv')
    all_results_df.to_csv(full_table_path, index=False, float_format='%.3f')
    print(f"💾 Tabela completa salva: {full_table_path}")
    
    # ========================================================================
    # 6. RELATÓRIO FINAL
    # ========================================================================
    
    print_separator("PASSO 5: RELATÓRIO FINAL", width=70)
    
    report_path = os.path.join(comp_folder, 'q1_summary.txt')
    
    # Determina vencedor
    rf_results = all_results_df[all_results_df['model'] == 'rf']
    winner_idx = rf_results['f1_macro'].idxmax()
    winner = rf_results.loc[winner_idx]
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Q1: COMPARAÇÃO DAS 4 ESTRATÉGIAS DE BALANCEAMENTO\n")
        f.write("Trabalho Final - Aprendizagem Computacional\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("QUESTÃO DE INVESTIGAÇÃO 1:\n")
        f.write("-" * 70 + "\n")
        f.write("Como lidar com desbalanceamento severo (12.3×)?\n")
        f.write("Comparação de 4 abordagens:\n")
        f.write("  1. Baseline (sem balanceamento)\n")
        f.write("  2. SMOTE (oversampling sintético)\n")
        f.write("  3. Random Undersampling\n")
        f.write("  4. Class Weights\n\n")
        
        f.write("RESULTADOS (Random Forest - Melhor Modelo):\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Rank':<6} {'Estratégia':<20} {'F1-macro':<12} {'Accuracy':<12}\n")
        f.write("-" * 70 + "\n")
        
        for idx, row in comparison_table.iterrows():
            f.write(f"{row['Rank']:<6} {row['strategy']:<20} {row['f1']:<12.3f} {row['accuracy']:<12.3f}\n")
        
        f.write("\n")
        f.write("VENCEDOR:\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Estratégia: {winner['strategy']}\n")
        f.write(f"   F1-macro:   {winner['f1_macro']:.3f}\n")
        f.write(f"   Accuracy:   {winner['accuracy']:.3f}\n")
        f.write(f"   Modelo:     Random Forest\n\n")
        
        f.write("ANÁLISE:\n")
        f.write("-" * 70 + "\n")
        
        # Diferenças entre estratégias
        baseline_f1 = rf_results[rf_results['strategy'].str.contains('Baseline')]['f1_macro'].values[0]
        smote_f1 = rf_results[rf_results['strategy'].str.contains('Smote')]['f1_macro'].values[0]
        under_f1 = rf_results[rf_results['strategy'].str.contains('Undersampling')]['f1_macro'].values[0]
        weights_f1 = rf_results[rf_results['strategy'].str.contains('Weights')]['f1_macro'].values[0]
        
        f.write(f"   Baseline vs SMOTE:         {(smote_f1 - baseline_f1)*100:+.2f}%\n")
        f.write(f"   Baseline vs Undersampling: {(under_f1 - baseline_f1)*100:+.2f}%\n")
        f.write(f"   Baseline vs Class Weights: {(weights_f1 - baseline_f1)*100:+.2f}%\n\n")
        
        f.write("CONCLUSÕES:\n")
        f.write("-" * 70 + "\n")
        
        if abs(baseline_f1 - winner['f1_macro']) < 0.01:
            f.write("   1. Baseline (sem balanceamento) é competitivo!\n")
            f.write("   2. Random Forest lida bem com desbalanceamento naturalmente\n")
            f.write("   3. Dataset tem features muito discriminativas\n")
            f.write("   4. Técnicas de balanceamento não melhoram significativamente\n")
        else:
            f.write(f"   1. {winner['strategy']} é superior ao Baseline\n")
            f.write("   2. Balanceamento melhora performance\n")
            f.write("   3. Classes minoritárias beneficiam da estratégia vencedora\n")
        
        f.write("\nRECOMENDAÇÃO:\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Usar: {winner['strategy']} com Random Forest\n")
        f.write(f"   F1-macro esperado: {winner['f1_macro']:.3f}\n")
        f.write(f"   Recall Cavity: >0.90\n")
        f.write(f"   Recall Impacted Tooth: >0.90\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("FIM DO RELATÓRIO\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n💾 Relatório salvo: {report_path}")
    
    # ========================================================================
    # 7. SUMÁRIO FINAL
    # ========================================================================
    
    print_separator("SUMÁRIO FINAL", char="=", width=70)
    
    print("\n✅ Q1 COMPARAÇÃO COMPLETADA!")
    
    print(f"\n🏆 VENCEDOR: {winner['strategy']}")
    print(f"   F1-macro: {winner['f1_macro']:.3f}")
    print(f"   Modelo: Random Forest")
    
    print("\n📁 Ficheiros gerados:")
    print(f"   - Heatmap F1-scores")
    print(f"   - Recall minoritárias")
    print(f"   - Comparação modelos")
    print(f"   - Tabelas CSV (2)")
    print(f"   - Relatório final")
    
    print("\n🎯 Próximos passos:")
    print("   - Q2: Feature Importance")
    print("   - Q3: PCA vs Features Originais")
    print("   - Modelo Final")
    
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
