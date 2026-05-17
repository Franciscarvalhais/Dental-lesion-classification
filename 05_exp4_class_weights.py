"""
SCRIPT 05: EXPERIÊNCIA 4 - CLASS WEIGHTS
Trabalho Final - Aprendizagem Computacional

Treina 5 modelos COM Class Weights (penaliza erros em classes raras).

Objetivo: Avaliar impacto de balanceamento por pesos de classe.

Dataset:
- Train: 7.857 exemplos (MESMO que baseline)
- Pesos aplicados durante treino (não altera dados!)
  - Fillings: 0.38
  - Implant: 1.13
  - Cavity: 3.62
  - Impacted Tooth: 4.67

Modelos:
- Logistic Regression
- k-Nearest Neighbors (usa sample_weight)
- Support Vector Machine
- Random Forest
- Naïve Bayes (usa sample_weight)

Execução:
    python scripts/05_exp4_class_weights.py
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
from src.balancing import get_class_weights_dict  # ← ADICIONA IMPORT!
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
    
    print_separator("EXPERIÊNCIA 4: CLASS WEIGHTS", char="=", width=70)
    
    # ========================================================================
    # 1. CARREGAR DADOS E WEIGHTS
    # ========================================================================
    
    print_separator("PASSO 1: CARREGAR DADOS E CLASS WEIGHTS", width=70)
    
    # Carrega dados baseline (MESMOS dados que Exp1!)
    data = np.load(os.path.join(DATA_PROCESSED_PATH, 'baseline.npz'))
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    # RECALCULA class weights (garante compatibilidade com labels numéricos!)
    # NÃO carrega do CSV porque lá tem strings como chaves
    class_weights = get_class_weights_dict(y_train, verbose=False)
    
    print(f"\n✅ Dados carregados:")
    print(f"   X_train: {X_train.shape}")
    print(f"   y_train: {y_train.shape}")
    print(f"   X_test:  {X_test.shape}")
    print(f"   y_test:  {y_test.shape}")
    
    print(f"\n⚖️  Class Weights (recalculados):")
    for cls_num, weight in sorted(class_weights.items(), key=lambda x: x[1]):
        cls_name = CLASS_NAMES[cls_num]
        print(f"   {cls_name:<18} {weight:>5.2f}")
    
    # Distribuição (com nomes bonitos!)
    show_distribution(y_train, "📊 Distribuição Train (Desbalanceado - MESMOS dados que Baseline)")
    
    print(f"\n💡 Pesos aplicam-se DURANTE treino (não alteram dados!)")
    
    # ========================================================================
    # 2. CRIAR PASTA DE RESULTADOS
    # ========================================================================
    
    exp_folder = create_experiment_folder('exp4_class_weights', verbose=True)
    
    # ========================================================================
    # 3. TREINAR MODELOS
    # ========================================================================
    
    print_separator("PASSO 2: TREINAR 5 MODELOS (Grid Search CV)", width=70)
    print("\n💡 Class Weights são aplicados automaticamente durante treino!")
    print("   Modelos que SUPORTAM class_weight: Logistic, SVM, RF")
    print("   Modelos que PRECISAM sample_weight: k-NN, Naïve Bayes\n")
    
    results = {}
    start_time_total = time.time()
    
    for i, model_name in enumerate(MODEL_NAMES, 1):
        print_separator(f"[{i}/5] {MODEL_NAMES_FULL[model_name]}", char="-", width=70)
        
        start_time = time.time()
        
        # Grid Search CV COM CLASS WEIGHTS!
        best_model, best_params, cv_score = train_with_gridsearch(
            model_name, X_train, y_train,
            class_weight=class_weights,  # ← APLICA PESOS!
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
            title=f'{MODEL_NAMES_FULL[model_name]} - Class Weights',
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
        title='Exp 4 (Class Weights): F1-score Macro Comparison',
        save_path=plot_path,
        show=False
    )
    
    print("\n📊 Plot: Accuracy Comparison...")
    plot_path = os.path.join(exp_folder, 'comparison_accuracy.png')
    plot_metrics_comparison(
        results,
        metric='accuracy',
        title='Exp 4 (Class Weights): Accuracy Comparison',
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
        f.write("EXPERIÊNCIA 4: CLASS WEIGHTS\n")
        f.write("Trabalho Final - Aprendizagem Computacional\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("1. CONFIGURAÇÃO\n")
        f.write("-" * 70 + "\n")
        f.write(f"   Estratégia:     Class Weights\n")
        f.write(f"   Train:          {len(y_train)} exemplos (MESMO que baseline!)\n")
        f.write(f"   Test:           {len(y_test)} exemplos\n")
        f.write(f"   Pesos aplicados durante treino:\n")
        for cls, weight in sorted(class_weights.items(), key=lambda x: x[1]):
            f.write(f"      {cls:<15} {weight:>5.2f}\n")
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
        f.write("   - Class weights penalizam erros em classes raras\n")
        f.write("   - Não altera dados (vs SMOTE/Undersampling)\n")
        f.write("   - Mais eficiente computacionalmente (dataset original)\n")
        f.write("   - Trade-off: Performance pode ser inferior a SMOTE\n\n")
        
        f.write("=" * 70 + "\n")
        f.write("FIM DO RELATÓRIO\n")
        f.write("=" * 70 + "\n")
    
    print(f"\n💾 Relatório salvo: {report_path}")
    
    # ========================================================================
    # 8. SUMÁRIO FINAL
    # ========================================================================
    
    print_separator("SUMÁRIO FINAL", char="=", width=70)
    
    print("\n✅ EXPERIÊNCIA 4 (CLASS WEIGHTS) COMPLETADA!")
    
    print(f"\n📊 Melhor modelo: {MODEL_NAMES_FULL[best_model_name]}")
    print(f"   F1-macro: {best_f1:.3f}")
    
    print("\n📁 Resultados salvos em:")
    print(f"   results/exp4_class_weights/")
    
    print("\n🎯 Próximo passo:")
    print("   Execute: python scripts/06_q1_comparison.py")
    print("   (Compara as 4 experiências!)")
    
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
