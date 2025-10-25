import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import time
import scipy.sparse as sp
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns

class ClassicalVectorizers:
    def __init__(self, corpus: List[Dict]):
        """
        Инициализация с корпусом текстов
        
        Args:
            corpus: Список словарей с ключом 'text'
        """
        self.corpus = corpus
        self.documents = [doc['text'] for doc in corpus]
        self.vectorizers = {}
        self.vectors = {}
        self.metrics = {}
    
    def one_hot_encoding(self, ngram_range: Tuple[int, int] = (1, 1)) -> sp.csr_matrix:
        """
        One-Hot Encoding для слов и n-грамм
        
        Args:
            ngram_range: Диапазон n-грамм
            
        Returns:
            Разреженная матрица one-hot векторов
        """
        vectorizer = CountVectorizer(
            binary=True,
            ngram_range=ngram_range,
            min_df=2,
            max_features=None
        )
        
        key = f"one_hot_{ngram_range[0]}_{ngram_range[1]}gram"
        self.vectorizers[key] = vectorizer
        vectors = vectorizer.fit_transform(self.documents)
        self.vectors[key] = vectors
        
        # Анализ метрик
        self._analyze_vectors(key, vectors)
        return vectors
    
    def bag_of_words(self, ngram_range: Tuple[int, int] = (1, 1), 
                    binary: bool = False) -> sp.csr_matrix:
        """
        Bag of Words с различными схемами
        
        Args:
            ngram_range: Диапазон n-грамм
            binary: Бинарное или частотное представление
            
        Returns:
            Разреженная матрица BoW векторов
        """
        vectorizer = CountVectorizer(
            binary=binary,
            ngram_range=ngram_range,
            min_df=2,
            max_features=None
        )
        
        scheme = "binary" if binary else "frequency"
        key = f"bow_{scheme}_{ngram_range[0]}_{ngram_range[1]}gram"
        self.vectorizers[key] = vectorizer
        vectors = vectorizer.fit_transform(self.documents)
        self.vectors[key] = vectors
        
        # Анализ метрик
        self._analyze_vectors(key, vectors)
        return vectors
    
    def tfidf_vectorizer(self, ngram_range: Tuple[int, int] = (1, 1),
                        smooth_idf: bool = True, 
                        sublinear_tf: bool = False) -> sp.csr_matrix:
        """
        TF-IDF векторизация
        
        Args:
            ngram_range: Диапазон n-грамм
            smooth_idf: Сглаживание IDF
            sublinear_tf: Сублинейное масштабирование TF
            
        Returns:
            Разреженная матрица TF-IDF векторов
        """
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=2,
            max_features=None,
            smooth_idf=smooth_idf,
            sublinear_tf=sublinear_tf,
            norm='l2'
        )
        
        smooth = "smooth" if smooth_idf else "nosmooth"
        sublinear = "sublinear" if sublinear_tf else "linear"
        key = f"tfidf_{smooth}_{sublinear}_{ngram_range[0]}_{ngram_range[1]}gram"
        self.vectorizers[key] = vectorizer
        vectors = vectorizer.fit_transform(self.documents)
        self.vectors[key] = vectors
        
        # Анализ метрик
        self._analyze_vectors(key, vectors)
        return vectors
    
    def _analyze_vectors(self, method_name: str, vectors: sp.csr_matrix):
        """Анализ характеристик векторного представления"""
        n_docs, n_features = vectors.shape
        sparsity = 1.0 - vectors.nnz / (n_docs * n_features)
        
        self.metrics[method_name] = {
            'dimensionality': n_features,
            'sparsity': sparsity,
            'sparsity_percentage': sparsity * 100,
            'non_zero_elements': vectors.nnz,
            'documents': n_docs,
            'memory_size_mb': vectors.data.nbytes / (1024 * 1024)
        }
    
    def compare_all_methods(self) -> pd.DataFrame:
        """
        Сравнение всех методов векторизации
        
        Returns:
            DataFrame с метриками всех методов
        """
        # One-Hot Encoding
        print("Applying One-Hot Encoding...")
        self.one_hot_encoding((1, 1))
        self.one_hot_encoding((1, 2))
        self.one_hot_encoding((1, 3))
        
        # Bag of Words
        print("Applying Bag of Words...")
        self.bag_of_words((1, 1), binary=False)
        self.bag_of_words((1, 2), binary=False)
        self.bag_of_words((1, 3), binary=False)
        self.bag_of_words((1, 1), binary=True)
        
        # TF-IDF
        print("Applying TF-IDF...")
        self.tfidf_vectorizer((1, 1), smooth_idf=True, sublinear_tf=False)
        self.tfidf_vectorizer((1, 2), smooth_idf=True, sublinear_tf=False)
        self.tfidf_vectorizer((1, 3), smooth_idf=True, sublinear_tf=False)
        self.tfidf_vectorizer((1, 1), smooth_idf=True, sublinear_tf=True)
        
        # Создание сводной таблицы
        metrics_df = pd.DataFrame.from_dict(self.metrics, orient='index')
        metrics_df = metrics_df.sort_values('dimensionality', ascending=False)
        
        return metrics_df
    
    def get_feature_names(self, method_name: str) -> List[str]:
        """Получение названий признаков для метода"""
        if method_name in self.vectorizers:
            return self.vectorizers[method_name].get_feature_names_out().tolist()
        return []
    
    def plot_metrics_comparison(self, metrics_df: pd.DataFrame):
        """Визуализация сравнения метрик"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Размерность
        metrics_df['dimensionality'].plot(kind='bar', ax=axes[0,0], 
                                         title='Размерность признакового пространства')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Разреженность
        metrics_df['sparsity_percentage'].plot(kind='bar', ax=axes[0,1],
                                              title='Разреженность (%)')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # Количество ненулевых элементов
        metrics_df['non_zero_elements'].plot(kind='bar', ax=axes[1,0],
                                            title='Количество ненулевых элементов')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # Использование памяти
        metrics_df['memory_size_mb'].plot(kind='bar', ax=axes[1,1],
                                         title='Память (МБ)')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('vectorization_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()

# Функция для загрузки корпуса
def load_corpus(file_path: str) -> List[Dict]:
    """Загрузка корпуса из JSONL файла"""
    corpus = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                corpus.append(json.loads(line))
    return corpus

# Пример использования
if __name__ == "__main__":
    # Загрузка корпуса
    corpus = load_corpus('corpus.jsonl')
    
    # Инициализация векторизатора
    vectorizer = ClassicalVectorizers(corpus)
    
    # Сравнение всех методов
    metrics_df = vectorizer.compare_all_methods()
    
    # Сохранение метрик
    metrics_df.to_csv('vectorization_metrics.csv', index=True)
    
    # Визуализация
    vectorizer.plot_metrics_comparison(metrics_df)
    
    print("Метрики векторизации:")
    print(metrics_df.round(3))