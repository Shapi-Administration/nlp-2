import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple
from secondClassical_vectorizers import ClassicalVectorizers

class DimensionalityReduction:
    def __init__(self, vectorizer: ClassicalVectorizers):
        """
        Инициализация с векторизатором
        
        Args:
            vectorizer: Объект ClassicalVectorizers
        """
        self.vectorizer = vectorizer
        self.svd_models = {}
        self.reduced_vectors = {}
    
    def apply_svd(self, vectors, method_name: str, n_components: int = 100) -> Tuple[np.ndarray, TruncatedSVD]:
        """
        Применение SVD для снижения размерности
        
        Args:
            vectors: Исходные векторы
            method_name: Название метода векторизации
            n_components: Количество компонент
            
        Returns:
            Уменьшенные векторы и модель SVD
        """
        svd = TruncatedSVD(
            n_components=n_components,
            algorithm='randomized',
            n_iter=10,
            random_state=42
        )
        
        reduced_vectors = svd.fit_transform(vectors)
        
        key = f"{method_name}_svd_{n_components}"
        self.svd_models[key] = svd
        self.reduced_vectors[key] = reduced_vectors
        
        return reduced_vectors, svd
    
    def analyze_variance_explained(self, vectors, max_components: int = 200) -> Dict:
        """
        Анализ объясненной дисперсии в зависимости от числа компонент
        
        Args:
            vectors: Исходные векторы
            max_components: Максимальное количество компонент для анализа
            
        Returns:
            Словарь с метриками
        """
        n_components_range = range(10, min(max_components, vectors.shape[1]-1), 20)
        explained_variances = []
        
        for n_comp in n_components_range:
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            svd.fit(vectors)
            explained_variances.append(svd.explained_variance_ratio_.sum())
        
        # Поиск оптимального числа компонент (95% дисперсии)
        optimal_components = None
        for n_comp, var in zip(n_components_range, explained_variances):
            if var >= 0.95:
                optimal_components = n_comp
                break
        
        return {
            'components_range': list(n_components_range),
            'explained_variances': explained_variances,
            'optimal_components': optimal_components
        }
    
    def visualize_components(self, vectors, method_name: str, n_components: int = 50):
        """
        Визуализация компонент SVD
        
        Args:
            vectors: Исходные векторы
            method_name: Название метода векторизации
            n_components: Количество компонент для визуализации
        """
        # Анализ дисперсии
        variance_analysis = self.analyze_variance_explained(vectors)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # График объясненной дисперсии
        axes[0,0].plot(variance_analysis['components_range'], 
                      variance_analysis['explained_variances'], 
                      marker='o')
        axes[0,0].axhline(y=0.95, color='r', linestyle='--', 
                         label='95% дисперсии')
        if variance_analysis['optimal_components']:
            axes[0,0].axvline(x=variance_analysis['optimal_components'], 
                             color='g', linestyle='--',
                             label=f'Оптимум: {variance_analysis["optimal_components"]} компонент')
        axes[0,0].set_xlabel('Количество компонент')
        axes[0,0].set_ylabel('Объясненная дисперсия')
        axes[0,0].set_title('Объясненная дисперсия vs Количество компонент')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Применение SVD
        reduced_vectors, svd = self.apply_svd(vectors, method_name, n_components)
        
        # Кумулятивная дисперсия
        cumulative_variance = np.cumsum(svd.explained_variance_ratio_)
        axes[0,1].plot(range(1, n_components + 1), cumulative_variance, marker='o')
        axes[0,1].axhline(y=0.95, color='r', linestyle='--', label='95% дисперсии')
        axes[0,1].set_xlabel('Количество компонент')
        axes[0,1].set_ylabel('Кумулятивная дисперсия')
        axes[0,1].set_title('Кумулятивная объясненная дисперсия')
        axes[0,1].legend()
        axes[0,1].grid(True)
        
        # Визуализация первых двух компонент
        if n_components >= 2:
            # t-SNE визуализация
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, vectors.shape[0]-1))
            tsne_vectors = tsne.fit_transform(reduced_vectors)
            
            axes[1,0].scatter(tsne_vectors[:, 0], tsne_vectors[:, 1], alpha=0.7)
            axes[1,0].set_xlabel('t-SNE компонента 1')
            axes[1,0].set_ylabel('t-SNE компонента 2')
            axes[1,0].set_title('t-SNE проекция документов')
            
            # UMAP визуализация
            umap_reducer = umap.UMAP(n_components=2, random_state=42)
            umap_vectors = umap_reducer.fit_transform(reduced_vectors)
            
            axes[1,1].scatter(umap_vectors[:, 0], umap_vectors[:, 1], alpha=0.7)
            axes[1,1].set_xlabel('UMAP компонента 1')
            axes[1,1].set_ylabel('UMAP компонента 2')
            axes[1,1].set_title('UMAP проекция документов')
        
        plt.tight_layout()
        plt.savefig(f'svd_analysis_{method_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return variance_analysis
    
    def interpret_components(self, vectors, method_name: str, n_components: int = 10, 
                           top_words: int = 10):
        """
        Интерпретация компонент SVD через ключевые слова
        
        Args:
            vectors: Исходные векторы
            method_name: Название метода векторизации
            n_components: Количество компонент для интерпретации
            top_words: Количество ключевых слов для каждой компоненты
        """
        if method_name not in self.vectorizer.vectorizers:
            print(f"Векторизатор {method_name} не найден")
            return
        
        vectorizer = self.vectorizer.vectorizers[method_name]
        feature_names = vectorizer.get_feature_names_out()
        
        # Применение SVD
        reduced_vectors, svd = self.apply_svd(vectors, method_name, n_components)
        
        # Анализ ключевых слов для каждой компоненты
        components = svd.components_
        
        print(f"\n=== Интерпретация {n_components} компонент для {method_name} ===")
        
        for i in range(n_components):
            component_weights = components[i]
            top_indices = np.argsort(component_weights)[-top_words:][::-1]
            top_words_list = [feature_names[idx] for idx in top_indices]
            top_weights = [component_weights[idx] for idx in top_indices]
            
            print(f"\nКомпонента {i+1} (объясненная дисперсия: {svd.explained_variance_ratio_[i]:.4f}):")
            for word, weight in zip(top_words_list, top_weights):
                print(f"  {word}: {weight:.4f}")
    
    def compare_different_components(self, vectors, method_name: str):
        """
        Сравнение качества представлений для разного числа компонент
        
        Args:
            vectors: Исходные векторы
            method_name: Название метода векторизации
        """
        component_range = [10, 50, 100, 200]
        reconstruction_errors = []
        explained_variances = []
        
        for n_comp in component_range:
            if n_comp < vectors.shape[1]:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                reduced = svd.fit_transform(vectors)
                reconstructed = svd.inverse_transform(reduced)
                
                # Ошибка реконструкции
                error = np.mean((vectors.toarray() - reconstructed) ** 2)
                reconstruction_errors.append(error)
                explained_variances.append(svd.explained_variance_ratio_.sum())
        
        # Визуализация сравнения
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].plot(component_range, reconstruction_errors, marker='o')
        axes[0].set_xlabel('Количество компонент')
        axes[0].set_ylabel('Ошибка реконструкции (MSE)')
        axes[0].set_title('Ошибка реконструкции vs Количество компонент')
        axes[0].grid(True)
        
        axes[1].plot(component_range, explained_variances, marker='o')
        axes[1].set_xlabel('Количество компонент')
        axes[1].set_ylabel('Объясненная дисперсия')
        axes[1].set_title('Объясненная дисперсия vs Количество компонент')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f'components_comparison_{method_name}.png', dpi=300, bbox_inches='tight')
        plt.show()

# Пример использования
if __name__ == "__main__":
    from secondClassical_vectorizers import load_corpus, ClassicalVectorizers
    
    # Загрузка и подготовка данных
    corpus = load_corpus('corpus.jsonl')
    vectorizer = ClassicalVectorizers(corpus)
    
    # Применение TF-IDF
    vectors = vectorizer.tfidf_vectorizer((1, 2), smooth_idf=True, sublinear_tf=False)
    method_name = "tfidf_smooth_linear_1_2gram"
    
    # Снижение размерности
    reducer = DimensionalityReduction(vectorizer)
    
    # Анализ дисперсии
    variance_analysis = reducer.visualize_components(vectors, method_name, n_components=50)
    
    # Интерпретация компонент
    reducer.interpret_components(vectors, method_name, n_components=5, top_words=8)
    
    # Сравнение разного числа компонент
    reducer.compare_different_components(vectors, method_name)