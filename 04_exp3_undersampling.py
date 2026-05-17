"""
SCRIPT 04: EXPERIÊNCIA 3 - RANDOM UNDERSAMPLING
Trabalho Final - Aprendizagem Computacional

Treina 5 modelos COM Random Undersampling (reduz classe maioritária).

Objetivo: Avaliar impacto de balanceamento por undersampling.

Dataset Undersampling:
- Train: ~4.698 exemplos (vs 7.857 baseline)
- Fillings reduzido: 5.159 → 2.000

Modelos:
- Logistic Regression
- k-Nearest Neighbors
- Support Vector Machine
- Random Forest
- Naïve Bayes

Execução:
    python scripts/04_exp3_undersampling.py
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
    
    print_separator("EXPERIÊNCIA 3: UNDERSAMPLING", char="=", width=70)
    
    # ========================================================================
    # 1. CARREGAR DADOS
    # ========================================================================
    
    print_separator("PASSO 1: CARREGAR DADOS UNDERSAMPLING", width=70)
    
    # Carrega arrays NumPy (COM UNDERSAMPLING!)
    data = np.load(os.path.join(DATA_PROCESSED_PATH, 'undersampling.npz'))
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"\n✅ Dados Undersampling carregados:")
    print(f"   X_train: {X_train.shape}")
    print(f"   y_train: {y_train.shape}")
    print(f"   X_test:  {X_test.shape}")
    print(f"   y_test:  {y_test.shape}")
    
    # Distribuição (com nomes bonitos!)
    show_distribution(y_train, "📊 Distribuição Train (PARCIALMENTE BALANCEADO)")
    
    print(f"\n💡 Dataset reduzido: 7.857 → {len(y_train)} (-{(7857-len(y_train))/7857*100:.1f}%)")
    print(f"   Fillings: 5.159 → 2.000 (evita perda excessiva de informação)")
    
    # ========================================================================
    # 2. CRIAR PASTA DE RESULTADOS
    # ========================================================================
    
    exp_folder = create_experiment_folder('exp3_undersampling', verbose=True)
    
    # ========================================================================
    # 3. TREINAR MODELOS
    # ========================================================================
    
    print_separator("PASSO 2: TREINAR 5 MODELOS (Grid Search CV)", width=70)
    print("\n⚠️  Com Undersampling, treino deve ser MAIS RÁPIDO!")
    print("   Dataset reduzido (~4.698 exemplos vs 7.857 baseline).\n")
    
    results = {}
    start_time_total = time.time()
    
    for i, model_name in enumerate(MODEL_NAMES, 1):
        print_separator(f"[{i}/5] {MODEL_NAMES_FULL[model_name]}", char="-", width=70)
        
        start_time = time.time()
        
        # Grid Search CV
        best_model, best_params, cv_score = train_with_gridsearch(
            model_name, X_train, y_train,
            class_weight=None,  # Não precisa (parcialmente balanceado)
            verbose=True
        )
        
        # Avalia no test set
        print(f"\n📊 Avaliando no Test Set...")
        metrics = evaluate_model(best_model, X_test, y_test, verbose=True)
        
        # Salva
        results[model_name] = {
            'model': best_model,
            'params': best_params,
            'cv_score': cv_score,
            **metrics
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
            title=f'{MODEL_NAMES_FULL[model_name]} - Undersampling',
            save_path=save_path,
            show=False
        )
    
    # ========================================================================
    # 5. SALVAR MÉTRICAS
    # ========================================================================
    
    print_separator("PASSO 4: SALVAR MÉTRICAS", width=70)
    
    # CSV
    metrics_path = os.path.join(exp_folder, 'metrics.csv')
    save_results_to_csv(results, metrics_path)
    
    # Reports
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
    
    print("\n📊 Plot: F1-score Comparison...")
    plot_path = os.path.join(exp_folder, 'comparison_f1.png')
    plot_metrics_comparison(
        results,
        metric='f1_macro',
        title='Exp 3 (Undersampling): F1-score Macro Comparison',
        save_path=plot_path,
        show=False
    )
    
    print("\n📊 Plot: Accuracy Comparison...")
    plot_path = os.path.join(exp_folder, 'comparison_accuracy.png')
    plot_metrics_comparison(
        results,
        metric='accuracy',
        title='Exp 3 (Undersampling): Accuracy Comparison',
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
        f.write("EXPERIÊNCIA 3: RANDOM UNDERSAMPLING\n")
        f.write("Trabalho Final - Aprendizagem Computacional\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("1. CONFIGURAÇÃO\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Estratégia:     Random Undersampling\n")
        f.write(f"   Train:          {len(y_train)} exemplos (vs 7.857 baseline)\n")
        f.write(f"   Test:           {len(y_test)} exemplos\n")
        f.write(f"   Redução:        Fillings 5.159 → 2.000 (balanceamento parcial)\n")
        f.write(f"   Modelos:        5\n")
        f.write(f"   Grid Search:    Sim\n")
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
        f.write("   - Undersampling remove exemplos da classe maioritária\n")
        f.write("   - Redução parcial evita perda excessiva de informação\n")
        f.write("   - Dataset menor → treino MAIS RÁPIDO que Baseline e SMOTE\n")
        f.write("   - Trade-off: Menos dados → possível perda de performance\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("FIM DO RELATÓRIO\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n💾 Relatório salvo: {report_path}")
    
    # ========================================================================
    # 8. SUMÁRIO FINAL
    # ========================================================================
    
    print_separator("SUMÁRIO FINAL", char="=", width=70)
    
    print("\n✅ EXPERIÊNCIA 3 (UNDERSAMPLING) COMPLETADA!")
    
    print(f"\n📊 Melhor modelo: {MODEL_NAMES_FULL[best_model_name]}")
    print(f"   F1-macro: {best_f1:.3f}")
    
    print("\n📁 Resultados salvos em:")
    print(f"   results/exp3_undersampling/")
    
    print("\n🎯 Próximo passo:")
    print("   Execute: python scripts/05_exp4_class_weights.py")
    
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
