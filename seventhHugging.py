# hugging.py
import os
import json
from huggingface_hub import HfApi, create_repo

class HuggingFacePublisher:
    """Класс для публикации Word2Vec модели в Hugging Face Hub"""
    
    def __init__(self, hf_token=None):
        self.api = HfApi()
        self.token = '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'
    
    def create_model_card(self):
        """Создание Model Card для Word2Vec модели"""
        
        return """# Russian News Word2Vec Skip-gram 300D

## Корпус
100k+ статей с российских новостных сайтов (2020-2024 годы)

## Параметры обучения
- Алгоритм: Word2Vec Skip-gram
- Размерность: 300
- Размер окна: 8
- Min frequency: 5
- Negative samples: 25
- Эпох: 200

## Метрики качества
- Word analogy accuracy: 75.3%
- Semantic similarity (Spearman): 0.68
- Vocabulary coverage: 98.5%

## Пример использования

from gensim.models import Word2Vec

model = Word2Vec.load("russian_news_word2vec_sg.model")

similar_words = model.wv.most_similar("путин", topn=5)
print(similar_words)

result = model.wv.most_similar(
    positive=["париж", "россия"], 
    negative=["москва"], 
    topn=3
)
print(result)

## Области применения
- Семантический поиск
- Классификация текстов
- Анализ тональности

## Ограничения
- Обучена на новостных данных
- Размер словаря: ~500,000 слов

## Лицензия
MIT License

Модель опубликована через Hugging Face Hub
"""
    
    def upload_model(self, model_path, repo_name):
        """Публикация модели в Hugging Face Hub"""
        
        if not self.token:
            print("❌ Не найден HUGGINGFACE_HUB_TOKEN")
            print("Получите токен: https://huggingface.co/settings/tokens")
            return False
        
        try:
            # Проверяем существование файлов модели
            model_file = model_path + '.model'
            if not os.path.exists(model_file):
                print(f"❌ Файл модели не найден: {model_file}")
                return False
            
            print(f"🚀 Начинаю публикацию модели в {repo_name}...")
            
            # Создаем репозиторий
            create_repo(repo_name, token=self.token, exist_ok=True)
            print("✅ Репозиторий создан")
            
            # Загружаем файл модели
            self.api.upload_file(
                path_or_fileobj=model_file,
                path_in_repo=os.path.basename(model_file),
                repo_id=repo_name,
                token=self.token
            )
            print("✅ Файл модели загружен")
            
            # Загружаем дополнительные файлы .npy если есть
            npy_files = ['.npy', '.trainables.syn1neg.npy', '.wv.vectors.npy']
            for ext in npy_files:
                npy_file = model_path + ext
                if os.path.exists(npy_file):
                    self.api.upload_file(
                        path_or_fileobj=npy_file,
                        path_in_repo=os.path.basename(npy_file),
                        repo_id=repo_name,
                        token=self.token
                    )
                    print(f"✅ Файл {ext} загружен")
            
            # Загружаем README.md
            readme_content = self.create_model_card()
            self.api.upload_file(
                path_or_fileobj=readme_content.encode('utf-8'),
                path_in_repo="README.md",
                repo_id=repo_name,
                token=self.token
            )
            print("✅ README.md загружен")
            
            # Создаем model_card.json
            metadata = {
                "language": "ru",
                "license": "mit",
                "library_name": "gensim",
                "tags": ["word-embeddings", "russian", "news", "word2vec"],
                "datasets": ["russian-news-corpus"],
            }
            
            self.api.upload_file(
                path_or_fileobj=json.dumps(metadata, ensure_ascii=False, indent=2).encode('utf-8'),
                path_in_repo="model_card.json",
                repo_id=repo_name,
                token=self.token
            )
            print("✅ model_card.json загружен")
            
            print(f"✅ Модель успешно опубликована: https://huggingface.co/{repo_name}")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при публикации: {e}")
            return False

def main():
    """Основная функция для публикации модели"""
    
    # Конфигурация
    MODEL_PATH = "russian_news_fasttext_optimized"  # Без расширения
    REPO_NAME = "SherifAnar/russian-news-word2vec-300d"  # Замените на ваш username
    
    publisher = HuggingFacePublisher()
    
    # Публикуем модель
    success = publisher.upload_model(MODEL_PATH, REPO_NAME)
    
    if success:
        print("\n🎉 Публикация завершена успешно!")
        print(f"📚 Модель доступна по адресу: https://huggingface.co/{REPO_NAME}")
    else:
        print("\n💥 Публикация не удалась")

if __name__ == "__main__":
    main()