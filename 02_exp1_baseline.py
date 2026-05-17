"""
SCRIPT 02: EXPERIÊNCIA 1 - BASELINE
Trabalho Final - Aprendizagem Computacional

Treina 5 modelos COM dados desbalanceados originais (SEM balanceamento).

Objetivo: Estabelecer baseline para comparação com estratégias de balanceamento.

Modelos:
- Logistic Regression
- k-Nearest Neighbors
- Support Vector Machine
- Random Forest
- Naïve Bayes

Execução:
    python scripts/02_exp1_baseline.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Adiciona pasta raiz ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_PROCESSED_PATH, MODEL_NAMES, MODEL_NAMES_FULL, CLASS_NAMES
from src.utils import print_separator, create_experiment_folder
from src.models import train_with_gridsearch
from src.evaluation import (
    evaluate_model, plot_confusion_matrix, plot_metrics_comparison,
    save_results_to_csv, print_classification_report
)

# Label encoder para converter números → nomes
_LABEL_ENCODER = LabelEncoder()
_LABEL_ENCODER.fit(CLASS_NAMES)

def show_distribution(y, title="Distribuição"):
    """Mostra distribuição com NOMES de classes"""
    if y.dtype.kind in ['i', 'u', 'f']:
        y_names = _LABEL_ENCODER.inverse_transform(y.astype(int))
    else:
        y_names = y
    
    unique, counts = np.unique(y_names, return_counts=True)
    print(f"\n{title}:")
    for cls, count in zip(unique, counts):
        pct = count / len(y) * 100
        print(f"   {cls:<18} {count:>5} ({pct:>5.1f}%)")


def main():
    """Função principal"""
    
    print_separator("EXPERIÊNCIA 1: BASELINE (SEM BALANCEAMENTO)", char="=", width=70)
    
    # ========================================================================
    # 1. CARREGAR DADOS
    # ========================================================================
    
    print_separator("PASSO 1: CARREGAR DADOS", width=70)
    
    # Carrega arrays NumPy
    data = np.load(os.path.join(DATA_PROCESSED_PATH, 'baseline.npz'))
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"\n✅ Dados carregados:")
    print(f"   X_train: {X_train.shape}")
    print(f"   y_train: {y_train.shape}")
    print(f"   X_test:  {X_test.shape}")
    print(f"   y_test:  {y_test.shape}")
    
    # Distribuição (com nomes bonitos!)
    show_distribution(y_train, "📊 Distribuição Train (Desbalanceado)")
    
    # ========================================================================
    # 2. CRIAR PASTA DE RESULTADOS
    # ========================================================================
    
    exp_folder = create_experiment_folder('exp1_baseline', verbose=True)
    
    # ========================================================================
    # 3. TREINAR MODELOS
    # ========================================================================
    
    print_separator("PASSO 2: TREINAR 5 MODELOS (Grid Search CV)", width=70)
    print("\n⚠️  ATENÇÃO: Grid Search pode demorar 10-20 minutos!")
    print("   Vai otimizar hiperparâmetros com 5-fold CV.\n")
    
    results = {}
    start_time_total = time.time()
    
    for i, model_name in enumerate(MODEL_NAMES, 1):
        print_separator(f"[{i}/5] {MODEL_NAMES_FULL[model_name]}", char="-", width=70)
        
        start_time = time.time()
        
        # Grid Search CV (otimiza hiperparâmetros)
        best_model, best_params, cv_score = train_with_gridsearch(
            model_name, X_train, y_train,
            class_weight=None,  # SEM class weight (baseline!)
            verbose=True
        )
        
        # Avalia no test set
        print(f"\n📊 Avaliando no Test Set...")
        metrics = evaluate_model(best_model, X_test, y_test, verbose=True)
        
        # Salva modelo e métricas
        results[model_name] = {
            'model': best_model,
            'params': best_params,
            'cv_score': cv_score,
            **metrics  # Adiciona todas as métricas
        }
        
        elapsed = time.time() - start_time
        print(f"\n⏱️  Tempo modelo: {elapsed:.1f}s")
        print("-" * 70)
    
    total_time = time.time() - start_time_total
    print(f"\n✅ TODOS OS 5 MODELOS TREINADOS!")
    print(f"⏱️  Tempo total: {total_time/60:.1f} minutos\n")
    
    # ========================================================================
    # 4. SALVAR CONFUSION MATRICES
    # ========================================================================
    
    print_separator("PASSO 3: CONFUSION MATRICES", width=70)
    
    for model_name in MODEL_NAMES:
        print(f"\n📊 Salvando Confusion Matrix: {MODEL_NAMES_FULL[model_name]}...")
        
        cm = results[model_name]['confusion_matrix']
        save_path = os.path.join(exp_folder, f'cm_{model_name}.png')
        
        plot_confusion_matrix(
            cm,
            title=f'{MODEL_NAMES_FULL[model_name]} - Baseline',
            save_path=save_path,
            show=False
        )
    
    # ========================================================================
    # 5. SALVAR MÉTRICAS
    # ========================================================================
    
    print_separator("PASSO 4: SALVAR MÉTRICAS", width=70)
    
    # CSV com todas as métricas
    metrics_path = os.path.join(exp_folder, 'metrics.csv')
    save_results_to_csv(results, metrics_path)
    
    # Classification reports
    print("\n📋 Salvando Classification Reports...")
    for model_name in MODEL_NAMES:
        report_path = os.path.join(exp_folder, f'report_{model_name}.txt')
        print_classification_report(
            y_test,
            results[model_name]['y_pred'],
            save_path=report_path
        )
    
    # ========================================================================
    # 6. PLOTS COMPARATIVOS
    # ========================================================================
    
    print_separator("PASSO 5: PLOTS COMPARATIVOS", width=70)
    
    # Plot 1: F1-score macro
    print("\n📊 Plot: F1-score Comparison...")
    plot_path = os.path.join(exp_folder, 'comparison_f1.png')
    plot_metrics_comparison(
        results,
        metric='f1_macro',
        title='Exp 1 (Baseline): F1-score Macro Comparison',
        save_path=plot_path,
        show=False
    )
    
    # Plot 2: Accuracy
    print("\n📊 Plot: Accuracy Comparison...")
    plot_path = os.path.join(exp_folder, 'comparison_accuracy.png')
    plot_metrics_comparison(
        results,
        metric='accuracy',
        title='Exp 1 (Baseline): Accuracy Comparison',
        save_path=plot_path,
        show=False
    )
    
    # ========================================================================
    # 7. RELATÓRIO RESUMIDO
    # ========================================================================
    
    print_separator("PASSO 6: RELATÓRIO RESUMIDO", width=70)
    
    report_path = os.path.join(exp_folder, 'summary.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("EXPERIÊNCIA 1: BASELINE (SEM BALANCEAMENTO)\n")
        f.write("Trabalho Final - Aprendizagem Computacional\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("1. CONFIGURAÇÃO\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Estratégia:     Baseline (sem balanceamento)\n")
        f.write(f"   Train:          {len(y_train)} exemplos\n")
        f.write(f"   Test:           {len(y_test)} exemplos\n")
        f.write(f"   Modelos:        5 (Logistic, k-NN, SVM, RF, Naïve Bayes)\n")
        f.write(f"   Grid Search:    Sim (otimização hiperparâmetros)\n")
        f.write(f"   CV Folds:       5\n\n")
        
        f.write("2. RESULTADOS (Test Set)\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Modelo':<25} {'Accuracy':<12} {'F1-macro':<12} {'Recall-macro':<12}\n")
        f.write("-" * 70 + "\n")
        
        for model_name in MODEL_NAMES:
            acc = results[model_name]['accuracy']
            f1 = results[model_name]['f1_macro']
            rec = results[model_name]['recall_macro']
            f.write(f"{MODEL_NAMES_FULL[model_name]:<25} {acc:<12.3f} {f1:<12.3f} {rec:<12.3f}\n")
        
        f.write("\n3. MELHOR MODELO\n")
        f.write("-" * 70 + "\n")
        
        # Encontra melhor por F1-macro
        best_model_name = max(results.keys(), key=lambda k: results[k]['f1_macro'])
        best_f1 = results[best_model_name]['f1_macro']
        
        f.write(f"   Modelo:       {MODEL_NAMES_FULL[best_model_name]}\n")
        f.write(f"   F1-macro:     {best_f1:.3f}\n")
        f.write(f"   Accuracy:     {results[best_model_name]['accuracy']:.3f}\n")
        f.write(f"   Recall-macro: {results[best_model_name]['recall_macro']:.3f}\n\n")
        
        f.write("4. RECALL POR CLASSE (Melhor Modelo)\n")
        f.write("-" * 70 + "\n")
        for cls, recall in results[best_model_name]['recall_per_class'].items():
            status = "✅" if recall >= 0.7 else "❌"
            f.write(f"   {status} {cls:<18} {recall:.3f}\n")
        
        f.write("\n5. OBSERVAÇÕES\n")
        f.write("-" * 70 + "\n")
        f.write("   - Dataset DESBALANCEADO (65.7% Fillings, 5.4% Impacted Tooth)\n")
        f.write("   - Espera-se BAIXO recall em classes minoritárias\n")
        f.write("   - Este é o BASELINE para comparação com balanceamento\n\n")
        
        f.write("6. FICHEIROS GERADOS\n")
        f.write("-" * 70 + "\n")
        f.write(f"   - metrics.csv (métricas completas)\n")
        f.write(f"   - cm_*.png (5 confusion matrices)\n")
        f.write(f"   - report_*.txt (5 classification reports)\n")
        f.write(f"   - comparison_*.png (2 plots comparativos)\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("FIM DO RELATÓRIO\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n💾 Relatório salvo: {report_path}")
    
    # ========================================================================
    # 8. SUMÁRIO FINAL
    # ========================================================================
    
    print_separator("SUMÁRIO FINAL", char="=", width=70)
    
    print("\n✅ EXPERIÊNCIA 1 (BASELINE) COMPLETADA!")
    
    print(f"\n📊 Melhor modelo: {MODEL_NAMES_FULL[best_model_name]}")
    print(f"   F1-macro: {best_f1:.3f}")
    
    print("\n📁 Resultados salvos em:")
    print(f"   results/exp1_baseline/")
    
    print("\n🎯 Próximo passo:")
    print("   Execute: python scripts/03_exp2_smote.py")
    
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
