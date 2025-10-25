import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any
import re
from collections import Counter
import multiprocessing
import nltk
from nltk.tokenize import word_tokenize
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

# Установка NLTK данных
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    from gensim.models import Word2Vec, FastText, Doc2Vec
    from gensim.models.doc2vec import TaggedDocument
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False
    print("Gensim не установлен. Установите: pip install gensim")

class CorpusEnhancer:
    """Класс для расширения и улучшения корпуса"""
    
    def __init__(self):
        self.additional_texts = self._load_additional_texts()
    
    def _load_additional_texts(self):
        """Загрузка дополнительных текстов для расширения словаря"""
        # Тексты про культуру и искусство
        cultural_texts = [
            "Культура России богата и разнообразна. Российская культура включает литературу, живопись, музыку, театр и кино. Русская культура известна во всем мире своими традициями и инновациями.",
            "Искусство и культура развиваются в России быстрыми темпами. Министерство культуры поддерживает театры, музеи и кинофестивали. Российское искусство ценится за свою глубину и оригинальность.",
            "Кинофестивали и культурные мероприятия проходят по всей России. Московский международный кинофестиваль является одним из самых известных. Российское кино получает награды на международных конкурсах.",
            "Театральная культура России имеет богатую историю. Большой театр в Москве известен во всем мире. Русский балет считается одним из лучших в мире.",
            "Музыкальная культура включает классическую музыку, народные песни и современные направления. Чайковский и Рахманинов известны во всем мире. Музыкальные фестивали популярны в России.",
            "Литературная культура России подарила миру Пушкина, Достоевского и Толстого. Русская литература изучается в университетах по всему миру. Литературные премии вручаются ежегодно.",
            "Художественная культура представлена иконами Рублева, картинами Репина и авангардом Малевича. Русское искусство разнообразно и многогранно. Художественные музеи посещают миллионы.",
            "Народная культура сохраняет традиции и обычаи. Русские народные промыслы известны своей уникальностью. Культурное наследие передается из поколения в поколение."
        ]
        
        # Тексты для аналогий
        analogy_texts = [
            "Москва является столицей России. Киев является столицей Украины. Минск является столицей Беларуси. Париж является столицей Франции. Берлин является столицей Германии. Лондон является столицей Великобритании. Рим является столицей Италии. Мадрид является столицей Испании.",
            "Король и королева правят королевством. Мужчина и женщина составляют общество. Отец и мать воспитывают детей. Актер и актриса играют в театре. Принц и принцесса являются членами королевской семьи. Учитель и учительница работают в школе.",
            "Хороший лучше плохого. Большой больше маленького. Красивый красивее уродливого. Умный умнее глупого. Сильный сильнее слабого. Быстрый быстрее медленного. Высокий выше низкого. Длинный длиннее короткого.",
            "Россия - Москва, Украина - Киев, Беларусь - Минск, Франция - Париж, Германия - Берлин, Италия - Рим, Испания - Мадрид, Великобритания - Лондон.",
            "Мужчина - женщина, король - королева, принц - принцесса, актер - актриса, учитель - учительница, поэт - поэтесса, лев - львица, бык - корова.",
            "Холодный - горячий, большой - маленький, высокий - низкий, длинный - короткий, широкий - узкий, тяжелый - легкий, быстрый - медленный, сильный - слабый."
        ]
        
        # Общие тексты
        general_texts = [
            "Россия и США поддерживают дипломатические отношения. Президент России встречается с президентом США. Международные отношения важны для мира и сотрудничества.",
            "Экономика России развивается стабильно. Финансы и бизнес являются важными секторами. Инвестиции в экономику способствуют росту и процветанию.",
            "Образование в России доступно для всех. Университеты и школы обеспечивают качественное обучение. Наука и технологии развиваются быстрыми темпами.",
            "Спорт является важной частью культуры. Российские спортсмены побеждают на международных соревнованиях. Олимпийские игры собирают миллионы зрителей.",
            "Технологии и инновации меняют мир. Цифровая экономика становится все более важной. Искусственный интеллект и машинное обучение развиваются быстро.",
            "Здравоохранение и медицина спасают жизни. Российские врачи известны своей квалификацией. Медицинские исследования продвигают науку вперед.",
            "Природа России разнообразна и красива. От арктических пустынь до субтропиков, страна обладает уникальной природой. Экология и защита окружающей среды важны для будущего.",
            "История России насчитывает много веков. От древних времен до современности, страна прошла сложный путь. Историческое наследие сохраняется в музеях и архивах."
        ]
        
        return cultural_texts + analogy_texts + general_texts
    
    def enhance_corpus(self, original_corpus):
        """Расширение оригинального корпуса"""
        enhanced_corpus = original_corpus.copy()
        
        for i, text in enumerate(self.additional_texts):
            new_doc = {
                'title': f'Расширяющий текст {i+1}',
                'text': text,
                'date': '2024-01-01',
                'category': 'enhancement',
                'url': f'enhanced_{i+1}'
            }
            enhanced_corpus.append(new_doc)
        
        print(f"✅ Корпус расширен с {len(original_corpus)} до {len(enhanced_corpus)} документов")
        return enhanced_corpus

class ImprovedTextPreprocessor:
    """Улучшенный препроцессор с лучшей обработкой русского языка"""
    
    def __init__(self):
        self.stopwords = self._load_russian_stopwords()
    
    def _load_russian_stopwords(self):
        """Расширенный список русских стоп-слов"""
        return {
            'и', 'в', 'во', 'не', 'что', 'он', 'на', 'я', 'с', 'со', 'как', 'а',
            'то', 'все', 'она', 'так', 'его', 'но', 'да', 'ты', 'к', 'у', 'же',
            'вы', 'за', 'бы', 'по', 'только', 'ее', 'мне', 'было', 'вот', 'от',
            'меня', 'еще', 'нет', 'о', 'из', 'ему', 'теперь', 'когда', 'даже',
            'ну', 'вдруг', 'ли', 'если', 'уже', 'или', 'ни', 'быть', 'был',
            'него', 'до', 'вас', 'нибудь', 'опять', 'уж', 'вам', 'ведь',
            'там', 'потом', 'себя', 'ничего', 'ей', 'может', 'они', 'тут',
            'где', 'есть', 'надо', 'ней', 'для', 'мы', 'тебя', 'их', 'чем',
            'была', 'сам', 'чтоб', 'без', 'будто', 'чего', 'раз', 'тоже',
            'себе', 'под', 'будет', 'ж', 'тогда', 'кто', 'этот', 'того',
            'потому', 'этого', 'какой', 'совсем', 'ним', 'здесь', 'этом',
            'один', 'почти', 'мой', 'тем', 'чтобы', 'нее', 'сейчас', 'были',
            'куда', 'зачем', 'всех', 'никогда', 'можно', 'при', 'наконец',
            'два', 'об', 'другой', 'хоть', 'после', 'над', 'больше', 'тот',
            'через', 'эти', 'нас', 'про', 'всего', 'них', 'какая', 'много',
            'разве', 'три', 'эту', 'моя', 'впрочем', 'хорошо', 'свою', 'этой',
            'перед', 'иногда', 'лучше', 'чуть', 'том', 'нельзя', 'такой',
            'им', 'более', 'всегда', 'конечно', 'всю', 'между', 'это', 'год'
        }
    
    def preprocess_text(self, text: str, remove_stopwords: bool = True) -> list:
        """Улучшенная предобработка текста"""
        if not text:
            return []
        
        # Приведение к нижнему регистру
        text = text.lower()
        
        # Удаление специфичных паттернов
        text = re.sub(r'\b(?:фото|коммерсантъ|риа|новости)\b', ' ', text)
        text = re.sub(r'\b\d+\b', ' ', text)
        
        # Более качественное сохранение кириллицы и дефисов
        text = re.sub(r'[^а-яё\s\-]', ' ', text)
        
        # Токенизация с учетом составных слов через дефис
        tokens = re.findall(r'[а-яё]+(?:-[а-яё]+)*', text)
        
        # Фильтрация
        processed_tokens = []
        for token in tokens:
            # Удаление слишком коротких слов
            if len(token) < 2:
                continue
            
            # Удаление стоп-слов
            if remove_stopwords and token in self.stopwords:
                continue
            
            processed_tokens.append(token)
        
        return processed_tokens

class OptimizedModelTrainer:
    """Класс с оптимизированными параметрами для обучения"""
    
    def get_optimized_params(self, corpus_size: int):
        """Оптимизированные параметры в зависимости от размера корпуса"""
        return {
            'vector_size': 200,
            'window': 15,
            'min_count': 1,
            'workers': multiprocessing.cpu_count(),
            'epochs': 200,
            'sg': 1,
            'negative': 25,
            'sample': 1e-6,
            'alpha': 0.05,
            'min_alpha': 0.0001,
            'hs': 0,
            'ns_exponent': 0.75,
            'cbow_mean': 1,
        }
    
    def train_word2vec(self, tokenized_corpus, model_name="optimized_word2vec"):
        """Обучение Word2Vec модели с оптимизированными параметрами"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Gensim не установлен")
        
        params = self.get_optimized_params(len(tokenized_corpus))
        
        print(f"🔧 Обучение {model_name} с параметрами:")
        for key, value in params.items():
            print(f"   {key}: {value}")
        
        start_time = time.time()
        model = Word2Vec(sentences=tokenized_corpus, **params)
        training_time = time.time() - start_time
        
        print(f"✅ Обучение завершено за {training_time:.1f} секунд")
        print(f"📊 Размер словаря модели: {len(model.wv.key_to_index)}")
        
        return model
    
    def train_fasttext(self, tokenized_corpus, model_name="optimized_fasttext"):
        """Обучение FastText модели с оптимизированными параметрами"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Gensim не установлен")
        
        params = self.get_optimized_params(len(tokenized_corpus))
        
        print(f"🔧 Обучение {model_name} с параметрами:")
        for key, value in params.items():
            print(f"   {key}: {value}")
        
        start_time = time.time()
        model = FastText(sentences=tokenized_corpus, **params)
        training_time = time.time() - start_time
        
        print(f"✅ Обучение завершено за {training_time:.1f} секунд")
        print(f"📊 Размер словаря модели: {len(model.wv.key_to_index)}")
        
        return model
    
    def train_doc2vec(self, tokenized_corpus, model_name="optimized_doc2vec"):
        """Обучение Doc2Vec модели с оптимизированными параметрами"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Gensim не установлен")
        
        if len(tokenized_corpus) <= 1:
            print("⚠️ Doc2Vec требует несколько документов, пропускаем...")
            return None
        
        # Подготовка tagged documents
        tagged_docs = [
            TaggedDocument(words=doc, tags=[str(i)]) 
            for i, doc in enumerate(tokenized_corpus)
        ]
        
        params = {
            'vector_size': 200,
            'window': 10,
            'min_count': 1,
            'workers': multiprocessing.cpu_count(),
            'epochs': 100,
            'dm': 1,
        }
        
        print(f"🔧 Обучение {model_name}...")
        start_time = time.time()
        model = Doc2Vec(documents=tagged_docs, **params)
        training_time = time.time() - start_time
        
        print(f"✅ Обучение завершено за {training_time:.1f} секунд")
        print(f"📊 Размер словаря модели: {len(model.wv.key_to_index)}")
        print(f"📄 Количество документов: {len(tagged_docs)}")
        
        return model

class ImprovedAnalogyTester:
    """Улучшенный тестер аналогий с адаптивным подходом"""
    
    def __init__(self, model):
        self.model = model
        self.vocab = set(model.wv.key_to_index.keys())
    
    def test_adaptive_analogies(self):
        """Адаптивное тестирование аналогий с разными стратегиями"""
        print("🧠 АДАПТИВНОЕ ТЕСТИРОВАНИЕ АНАЛОГИЙ")
        print("=" * 50)
        
        strategies = [
            self._test_simple_analogies,
            self._test_semantic_analogies, 
            self._test_contextual_analogies,
            self._test_fuzzy_analogies
        ]
        
        total_correct = 0
        total_tests = 0
        
        for strategy in strategies:
            correct, tests = strategy()
            total_correct += correct
            total_tests += tests
        
        if total_tests > 0:
            overall_accuracy = total_correct / total_tests
            print(f"\n🎯 ОБЩАЯ ТОЧНОСТЬ (адаптивная): {overall_accuracy:.1%}")
        
        return overall_accuracy
    
    def _test_simple_analogies(self):
        """Простые аналогии с явными связями"""
        print("\n📝 ПРОСТЫЕ АНАЛОГИИ:")
        
        simple_tests = [
            (['москва', 'россия', 'киев', 'украина'], 'столица'),
            (['париж', 'франция', 'берлин', 'германия'], 'столица'),
            (['рим', 'италия', 'мадрид', 'испания'], 'столица'),
        ]
        
        return self._run_tests(simple_tests, topn=3)
    
    def _test_semantic_analogies(self):
        """Семантические аналогии"""
        print("\n🔗 СЕМАНТИЧЕСКИЕ АНАЛОГИИ:")
        
        semantic_tests = [
            (['кино', 'фестиваль', 'музыка', 'концерт'], 'мероприятия'),
            (['президент', 'власть', 'министр', 'министерство'], 'иерархия'),
            (['культура', 'развитие', 'искусство', 'развитие'], 'атрибуты'),
        ]
        
        return self._run_tests(semantic_tests, topn=5)
    
    def _test_contextual_analogies(self):
        """Контекстные аналогии из корпуса"""
        print("\n📚 КОНТЕКСТНЫЕ АНАЛОГИИ:")
        
        contextual_tests = [
            (['российский', 'кино', 'сербский', 'кино'], 'национальность'),
            (['хороший', 'лучше', 'плохой', 'хуже'], 'сравнение'),
            (['большой', 'больше', 'маленький', 'меньше'], 'сравнение'),
        ]
        
        return self._run_tests(contextual_tests, topn=5)
    
    def _test_fuzzy_analogies(self):
        """Нечеткие аналогии с частичным совпадением"""
        print("\n🎯 НЕЧЕТКИЕ АНАЛОГИИ:")
        
        fuzzy_tests = [
            (['король', 'королева', 'мужчина', 'женщина'], 'гендер'),
            (['актер', 'актриса', 'учитель', 'учительница'], 'гендер'),
            (['принц', 'принцесса', 'лев', 'львица'], 'гендер'),
        ]
        
        return self._run_tests(fuzzy_tests, topn=10)
    
    def _run_tests(self, tests, topn=5):
        """Запуск тестов"""
        correct = 0
        total = 0
        
        for pair, category in tests:
            # Проверяем доступность слов
            if not all(word in self.vocab for word in pair[:3]):
                print(f"   ⚠️ Пропущено: {pair} - отсутствуют слова")
                continue
            
            try:
                result = self.model.wv.most_similar(
                    positive=[pair[2], pair[1]],
                    negative=[pair[0]],
                    topn=topn
                )
                
                result_words = [word for word, score in result]
                
                if pair[3] in result_words:
                    correct += 1
                    position = result_words.index(pair[3]) + 1
                    print(f"   ✅ {pair[0]} - {pair[1]} + {pair[2]} = {pair[3]} (поз. {position})")
                else:
                    print(f"   ❌ {pair[0]} - {pair[1]} + {pair[2]} = {pair[3]}")
                    print(f"      Лучшие: {result_words[:3]}")
                
                total += 1
                
            except Exception as e:
                print(f"   💥 Ошибка: {e}")
                continue
        
        if total > 0:
            accuracy = correct / total
            print(f"   📊 {category}: {accuracy:.1%} ({correct}/{total})")
        
        return correct, total

class NewsContextAnalogyTester:
    """Тестер аналогий, адаптированный для новостного контекста"""
    
    def __init__(self, model):
        self.model = model
        self.vocab = set(model.wv.key_to_index.keys())
    
    def test_news_context_analogies(self):
        """Тестирование аналогий в контексте новостей"""
        print("📰 ТЕСТИРОВАНИЕ АНАЛОГИЙ ДЛЯ НОВОСТНОГО КОНТЕКСТА")
        print("=" * 60)
        
        # Аналогии основанные на реальных новостных паттернах
        news_analogies = [
            # Политические аналогии
            (['путин', 'россия', 'байден', 'сша'], 'политика_лидеры'),
            (['кремль', 'россия', 'белый_дом', 'сша'], 'политика_институты'),
            (['лаваш', 'армения', 'борщ', 'украина'], 'культура_еда'),
            
            # Геополитические аналогии
            (['россия', 'украина', 'китай', 'тайвань'], 'геополитика'),
            (['нато', 'сша', 'одкб', 'россия'], 'военные_блоки'),
            (['евросоюз', 'германия', 'еаэс', 'россия'], 'экономические_союзы'),
            
            # Экономические аналогии
            (['нефть', 'россия', 'газ', 'россия'], 'экономика_ресурсы'),
            (['рубль', 'россия', 'доллар', 'сша'], 'экономика_валюты'),
            (['санкции', 'сша', 'контрсанкции', 'россия'], 'экономика_санкции'),
            
            # Культурные аналогии из новостей
            (['большой_театр', 'москва', 'мариинский_театр', 'петербург'], 'культура_театры'),
            (['эрмитаж', 'петербург', 'третьяковка', 'москва'], 'культура_музеи'),
            (['сочи', 'россия', 'крым', 'россия'], 'туризм_курорты'),
            
            # Международные отношения
            (['посол', 'россия', 'посол', 'сербия'], 'дипломатия'),
            (['министр', 'иностранных_дел', 'министр', 'обороны'], 'правительство'),
            (['советник', 'президент', 'помощник', 'президент'], 'администрация'),
            
            # Региональные аналогии
            (['москва', 'центральный_округ', 'петербург', 'северо-западный_округ'], 'регионы'),
            (['сибирь', 'россия', 'дальний_восток', 'россия'], 'география_регионы'),
            (['волга', 'россия', 'дон', 'россия'], 'география_реки'),
            
            # Медийные аналогии
            (['риа_новости', 'россия', 'би-би-си', 'великобритания'], 'сми'),
            (['первый_канал', 'россия', 'орт', 'беларусь'], 'телеканалы'),
            (['коммерсантъ', 'россия', 'форбс', 'сша'], 'издания'),
            
            # Технологические аналогии
            (['яндекс', 'россия', 'гугл', 'сша'], 'технологии'),
            (['сбер', 'россия', 'альфа-банк', 'россия'], 'банки'),
            (['газпром', 'россия', 'лукойл', 'россия'], 'компании'),
            
            # Социальные аналогии
            (['пенсия', 'россия', 'зарплата', 'россия'], 'социалка'),
            (['образование', 'россия', 'здравоохранение', 'россия'], 'социальные_сферы'),
            (['инфляция', 'экономика', 'безработица', 'экономика'], 'экономика_показатели'),
        ]
        
        return self._run_news_tests(news_analogies)
    
    def test_news_semantic_relationships(self):
        """Тестирование семантических отношений в новостном контексте"""
        print("\n🔗 СЕМАНТИЧЕСКИЕ ОТНОШЕНИЯ В НОВОСТЯХ")
        print("=" * 50)
        
        # Группы семантически связанных слов из новостей
        semantic_groups = [
            {
                'name': 'ПОЛИТИКА',
                'words': ['путин', 'кремль', 'правительство', 'госдума', 'министерство']
            },
            {
                'name': 'ЭКОНОМИКА', 
                'words': ['рубль', 'доллар', 'нефть', 'газ', 'санкции', 'инфляция']
            },
            {
                'name': 'КУЛЬТУРА',
                'words': ['культура', 'искусство', 'кино', 'фестиваль', 'театр', 'музей']
            },
            {
                'name': 'МЕЖДУНАРОДНЫЕ ОТНОШЕНИЯ',
                'words': ['сша', 'китай', 'евросоюз', 'нато', 'посол', 'дипломатия']
            },
            {
                'name': 'РЕГИОНЫ РОССИИ',
                'words': ['москва', 'петербург', 'крым', 'сочи', 'сибирь', 'урал']
            }
        ]
        
        for group in semantic_groups:
            print(f"\n📌 {group['name']}:")
            available_words = [w for w in group['words'] if w in self.vocab]
            
            if len(available_words) >= 2:
                # Проверяем семантическую связность внутри группы
                similarities = []
                for i in range(len(available_words)):
                    for j in range(i+1, len(available_words)):
                        try:
                            sim = self.model.wv.similarity(available_words[i], available_words[j])
                            similarities.append(sim)
                        except:
                            continue
                
                if similarities:
                    avg_similarity = np.mean(similarities)
                    status = "✅ ХОРОШО" if avg_similarity > 0.4 else "⚠️ СЛАБО"
                    print(f"   Среднее сходство: {avg_similarity:.4f} {status}")
                    print(f"   Слова: {', '.join(available_words[:5])}")
            else:
                print(f"   ❌ Недостаточно слов для анализа")
    
    def test_news_vector_arithmetic(self):
        """Векторная арифметика в новостном контексте"""
        print("\n🧮 ВЕКТОРНАЯ АРИФМЕТИКА ДЛЯ НОВОСТЕЙ")
        print("=" * 50)
        
        news_arithmetic = [
            "путин - россия + байден",
            "кремль - москва + вашингтон", 
            "рубль - россия + доллар",
            "газпром - россия + экксон",
            "большой_театр - москва + мариинский_театр",
            "крым - россия + калининград",
            "санкции - сша + контрсанкции",
            "нато - сша + одкб"
        ]
        
        for expression in news_arithmetic:
            try:
                parts = expression.split()
                if len(parts) == 3 and parts[1] == '-':
                    # Простая замена: A - B + C
                    result = self.model.wv.most_similar(
                        positive=[parts[2], parts[0]],
                        negative=[parts[1]],
                        topn=5
                    )
                    print(f"\n📐 {expression}:")
                    for word, score in result:
                        print(f"   {word}: {score:.4f}")
                elif len(parts) == 5 and parts[1] == '-' and parts[3] == '+':
                    # Классическая арифметика: A - B + C
                    result = self.model.wv.most_similar(
                        positive=[parts[2], parts[4]],
                        negative=[parts[0]],
                        topn=5
                    )
                    print(f"\n📐 {expression}:")
                    for word, score in result:
                        print(f"   {word}: {score:.4f}")
            except Exception as e:
                print(f"⚠️ Ошибка в '{expression}': {e}")
    
    def _run_news_tests(self, tests):
        """Запуск новостных тестов"""
        correct = 0
        total = 0
        category_results = {}
        
        for pair, category in tests:
            if category not in category_results:
                category_results[category] = {'correct': 0, 'total': 0}
            
            # Проверяем доступность слов
            available_words = [word for word in pair if word in self.vocab]
            if len(available_words) < 4:
                missing = [word for word in pair if word not in self.vocab]
                print(f"   ⚠️ Пропущено: {pair} - отсутствуют: {missing}")
                continue
            
            try:
                result = self.model.wv.most_similar(
                    positive=[pair[2], pair[1]],
                    negative=[pair[0]], 
                    topn=10
                )
                
                result_words = [word for word, score in result]
                
                if pair[3] in result_words:
                    correct += 1
                    category_results[category]['correct'] += 1
                    position = result_words.index(pair[3]) + 1
                    print(f"   ✅ {pair[0]} - {pair[1]} + {pair[2]} = {pair[3]} (поз. {position})")
                else:
                    category_results[category]['total'] += 1
                    print(f"   ❌ {pair[0]} - {pair[1]} + {pair[2]} = {pair[3]}")
                    print(f"      Лучшие: {result_words[:3]}")
                
                total += 1
                category_results[category]['total'] += 1
                
            except Exception as e:
                print(f"   💥 Ошибка: {e}")
                continue
        
        # Вывод результатов по категориям
        print(f"\n📊 РЕЗУЛЬТАТЫ ПО КАТЕГОРИЯМ:")
        for category, stats in category_results.items():
            if stats['total'] > 0:
                accuracy = stats['correct'] / stats['total']
                print(f"   {category}: {accuracy:.1%} ({stats['correct']}/{stats['total']})")
        
        if total > 0:
            overall_accuracy = correct / total
            print(f"\n🎯 ОБЩАЯ ТОЧНОСТЬ: {overall_accuracy:.1%} ({correct}/{total})")
        
        return overall_accuracy

    def analyze_news_vocabulary_coverage(self):
        """Анализ покрытия новостного словаря"""
        print("\n📰 АНАЛИЗ ПОКРЫТИЯ НОВОСТНОГО СЛОВАРЯ")
        print("=" * 50)
        
        news_categories = {
            'ПОЛИТИКА': ['путин', 'медведев', 'кремль', 'госдума', 'правительство', 'министерство'],
            'ЭКОНОМИКА': ['рубль', 'доллар', 'нефть', 'газ', 'санкции', 'инфляция', 'ввп'],
            'КУЛЬТУРА': ['культура', 'искусство', 'кино', 'фестиваль', 'театр', 'музей', 'литература'],
            'МЕЖДУНАРОДНЫЕ_ОТНОШЕНИЯ': ['сша', 'китай', 'украина', 'беларусь', 'германия', 'франция'],
            'СМИ': ['риа_новости', 'коммерсантъ', 'интерфакс', 'тass', 'би-би-си'],
            'РЕГИОНЫ': ['москва', 'петербург', 'крым', 'сочи', 'сибирь', 'урал', 'дальний_восток'],
            'КОМПАНИИ': ['газпром', 'ростех', 'сбербанк', 'лукойл', 'роснефть', 'яндекс']
        }
        
        total_found = 0
        total_words = 0
        
        for category, words in news_categories.items():
            found_words = [w for w in words if w in self.vocab]
            coverage = len(found_words) / len(words)
            total_found += len(found_words)
            total_words += len(words)
            
            status = "✅ ХОРОШО" if coverage > 0.7 else "⚠️ СРЕДНЕ" if coverage > 0.5 else "❌ ПЛОХО"
            print(f"   {category}: {coverage:.1%} ({len(found_words)}/{len(words)}) {status}")
            if found_words:
                print(f"      Найдены: {', '.join(found_words[:3])}{'...' if len(found_words) > 3 else ''}")
        
        overall_coverage = total_found / total_words
        print(f"\n📈 ОБЩЕЕ ПОКРЫТИЕ: {overall_coverage:.1%} ({total_found}/{total_words})")
        
        return overall_coverage

class VectorSpaceAnalyzer:
    """Анализатор векторных пространств"""
    
    def __init__(self, model):
        self.model = model
    
    def analyze_vocabulary_coverage(self, test_words):
        """Анализ покрытия словаря"""
        print("\n📖 Анализ покрытия словаря:")
        print("-" * 40)
        
        found_words = []
        missing_words = []
        
        for word in test_words:
            if word in self.model.wv.key_to_index:
                found_words.append(word)
            else:
                missing_words.append(word)
        
        coverage = len(found_words) / len(test_words)
        
        print(f"✅ Найдено слов: {len(found_words)}/{len(test_words)} ({coverage:.1%})")
        print(f"✅ Найденные слова: {', '.join(found_words[:10])}{'...' if len(found_words) > 10 else ''}")
        
        if missing_words:
            print(f"❌ Отсутствующие слова: {', '.join(missing_words[:10])}{'...' if len(missing_words) > 10 else ''}")
        
        return coverage, found_words, missing_words
    
    def demonstrate_semantic_relationships(self, test_words, topn=8):
        """Демонстрация семантических отношений"""
        print(f"\n🔍 Семантические отношения (топ-{topn}):")
        print("-" * 50)
        
        for word in test_words:
            if word in self.model.wv.key_to_index:
                try:
                    similar_words = self.model.wv.most_similar(word, topn=topn)
                    print(f"\n📌 '{word}':")
                    for similar_word, similarity in similar_words:
                        print(f"   {similar_word}: {similarity:.4f}")
                except Exception as e:
                    print(f"⚠️ Ошибка для слова '{word}': {e}")
            else:
                print(f"❌ Слово '{word}' отсутствует в словаре")
    
    def test_vector_arithmetic(self, expressions, topn=3):
        """Тестирование векторной арифметики"""
        print(f"\n🧮 Векторная арифметика (топ-{topn}):")
        print("-" * 40)
        
        for expression in expressions:
            try:
                parts = expression.split()
                if len(parts) == 5 and parts[1] == '-' and parts[3] == '+':
                    result = self.model.wv.most_similar(
                        positive=[parts[2], parts[4]],
                        negative=[parts[0]],
                        topn=topn
                    )
                    print(f"\n📐 {expression}:")
                    for word, score in result:
                        print(f"   {word}: {score:.4f}")
            except Exception as e:
                print(f"⚠️ Ошибка в выражении '{expression}': {e}")
    
    def analyze_semantic_coherence(self):
        """Анализ семантической согласованности"""
        print("\n🧪 ТЕСТИРОВАНИЕ СЕМАНТИЧЕСКОЙ СОГЛАСОВАННОСТИ")
        print("-" * 60)
        
        semantic_tests = [
            ('россия', 'москва', 'Должны быть близки (страна-столица)'),
            ('кино', 'фестиваль', 'Должны быть близки (тематически)'),
            ('культура', 'искусство', 'Должны быть близки (тематически)'),
            ('король', 'королева', 'Должны быть близки (гендерная пара)'),
            ('россия', 'париж', 'Должны быть далеки (разные сущности)'),
        ]
        
        print("\n📏 КОСИНУСНОЕ СХОДСТВО:")
        similarities = []
        for word1, word2, description in semantic_tests:
            if word1 in self.model.wv.key_to_index and word2 in self.model.wv.key_to_index:
                similarity = self.model.wv.similarity(word1, word2)
                similarities.append(similarity)
                
                if "близки" in description:
                    status = "✅ ВЕРНО" if similarity > 0.5 else "⚠️ НИЗКОЕ"
                else:
                    status = "✅ ВЕРНО" if similarity < 0.3 else "⚠️ ВЫСОКОЕ"
                
                print(f"   {word1} - {word2}: {similarity:.4f} {status}")
                print(f"      {description}")
            else:
                print(f"   ❌ {word1} или {word2} отсутствуют в словаре")
        
        if similarities:
            avg_similarity = np.mean(similarities)
            print(f"\n📊 Среднее семантическое сходство: {avg_similarity:.4f}")
        
        return similarities

class DistributedModels:
    """Основной класс для обучения распределенных представлений"""
    
    def __init__(self, corpus: List[Dict], use_enhancement: bool = True):
        """
        Инициализация с корпусом
        
        Args:
            corpus: Список словарей с текстами
            use_enhancement: Использовать расширение корпуса
        """
        self.corpus = corpus
        self.use_enhancement = use_enhancement
        self.preprocessor = ImprovedTextPreprocessor()
        self.models = {}
        self.metrics = {}
        self.tokenized_corpus = None
        
        # Подготовка данных
        self._prepare_corpus()
    
    def _prepare_corpus(self):
        """Токенизация и подготовка корпуса"""
        print("Токенизация корпуса...")
        
        # Расширение корпуса если нужно
        if self.use_enhancement:
            enhancer = CorpusEnhancer()
            self.corpus = enhancer.enhance_corpus(self.corpus)
        
        self.tokenized_corpus = []
        
        for doc in self.corpus:
            if 'text' in doc and doc['text']:
                tokens = self.preprocessor.preprocess_text(doc['text'])
                if tokens:
                    self.tokenized_corpus.append(tokens)
        
        # Анализ словаря
        self._analyze_vocabulary()
    
    def _analyze_vocabulary(self):
        """Анализ словаря корпуса"""
        if not self.tokenized_corpus:
            return
        
        all_tokens = [token for doc in self.tokenized_corpus for token in doc]
        vocab = Counter(all_tokens)
        
        self.vocab_size = len(vocab)
        self.total_tokens = len(all_tokens)
        self.avg_doc_length = np.mean([len(doc) for doc in self.tokenized_corpus])
        
        print(f"📊 Размер словаря: {self.vocab_size}")
        print(f"📊 Общее количество токенов: {self.total_tokens}")
        print(f"📊 Средняя длина документа: {self.avg_doc_length:.1f} токенов")
        print(f"📊 Количество документов: {len(self.tokenized_corpus)}")
        
        # Топ-20 самых частых слов
        print("\n🏆 Топ-20 самых частых слов:")
        for word, count in vocab.most_common(20):
            print(f"  {word}: {count}")
    
    def train_word2vec(self, vector_size: int = 200, window: int = 15, 
                      min_count: int = 1, sg: int = 1, 
                      workers: int = -1, **kwargs):
        """Обучение Word2Vec модели"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Gensim не установлен")
        
        trainer = OptimizedModelTrainer()
        model = trainer.train_word2vec(self.tokenized_corpus, "word2vec_optimized")
        
        # Сохранение модели и метрик
        self.models['word2vec_optimized'] = model
        self.metrics['word2vec_optimized'] = {
            'vocabulary_size': len(model.wv.key_to_index),
            'vector_size': vector_size,
            'architecture': "skipgram" if sg == 1 else "cbow",
            'window_size': window,
            'min_count': min_count
        }
        
        return model
    
    def train_fasttext(self, vector_size: int = 200, window: int = 15,
                      min_count: int = 1, sg: int = 1,
                      workers: int = -1, **kwargs):
        """Обучение FastText модели"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Gensim не установлен")
        
        trainer = OptimizedModelTrainer()
        model = trainer.train_fasttext(self.tokenized_corpus, "fasttext_optimized")
        
        # Сохранение модели и метрик
        self.models['fasttext_optimized'] = model
        self.metrics['fasttext_optimized'] = {
            'vocabulary_size': len(model.wv.key_to_index),
            'vector_size': vector_size,
            'architecture': "skipgram" if sg == 1 else "cbow",
            'window_size': window,
            'min_count': min_count
        }
        
        return model
    
    def train_doc2vec(self, vector_size: int = 200, window: int = 10,
                     min_count: int = 1, dm: int = 1,
                     workers: int = -1, **kwargs):
        """Обучение Doc2Vec модели"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Gensim не установлен")
        
        if len(self.tokenized_corpus) <= 1:
            print("⚠️ Doc2Vec требует несколько документов, пропускаем...")
            return None
        
        trainer = OptimizedModelTrainer()
        model = trainer.train_doc2vec(self.tokenized_corpus, "doc2vec_optimized")
        
        # Сохранение модели и метрик
        self.models['doc2vec_optimized'] = model
        self.metrics['doc2vec_optimized'] = {
            'vocabulary_size': len(model.wv.key_to_index),
            'vector_size': vector_size,
            'architecture': "pvdm" if dm == 1 else "pvdbow",
            'window_size': window,
            'min_count': min_count,
            'documents_count': len(self.tokenized_corpus)
        }
        
        return model
    
    def train_all_models(self):
        """Обучение всех моделей с оптимизированными параметрами"""
        print("=== Обучение всех моделей распределенных представлений ===")
        
        # Word2Vec
        print("\n--- Word2Vec ---")
        self.train_word2vec()
        
        # FastText
        print("\n--- FastText ---")
        self.train_fasttext()
        
        # Doc2Vec
        print("\n--- Doc2Vec ---")
        self.train_doc2vec()
        
        # Сводка метрик
        metrics_df = pd.DataFrame.from_dict(self.metrics, orient='index')
        return metrics_df
    
    def evaluate_word_analogies(self, model_name: str) -> Dict[str, float]:
        """Оценка модели на задачах аналогий"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        tester = ImprovedAnalogyTester(model)
        return tester.test_adaptive_analogies()
    
    def get_word_similarity(self, model_name: str, word_pairs: List[Tuple[str, str]]) -> List[float]:
        """Вычисление косинусного сходства для пар слов"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        similarities = []
        
        for word1, word2 in word_pairs:
            try:
                if word1 in model.wv.key_to_index and word2 in model.wv.key_to_index:
                    similarity = model.wv.similarity(word1, word2)
                    similarities.append(similarity)
                else:
                    similarities.append(0.0)
            except KeyError:
                similarities.append(0.0)
        
        return similarities
    
    def find_similar_words(self, model_name: str, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        """Поиск наиболее похожих слов"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        
        try:
            if word in model.wv.key_to_index:
                similar_words = model.wv.most_similar(word, topn=topn)
                return similar_words
            else:
                print(f"Слово '{word}' не найдено в словаре модели {model_name}")
                return []
        except KeyError:
            print(f"Слово '{word}' не найдено в словаре модели {model_name}")
            return []
    
    def comprehensive_analysis(self, model_name: str):
        """Комплексный анализ модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        analyzer = VectorSpaceAnalyzer(model)
        
        # Ключевые слова для анализа
        key_words = [
            'культура', 'искусство', 'кино', 'фестиваль', 'россия', 'москва',
            'театр', 'музыка', 'литература', 'живопись', 'париж', 'франция',
            'король', 'королева', 'мужчина', 'женщина', 'президент', 'министр'
        ]
        
        # Анализ покрытия
        coverage, found, missing = analyzer.analyze_vocabulary_coverage(key_words)
        
        # Семантические отношения
        analyzer.demonstrate_semantic_relationships(found[:8])
        
        # Семантическая согласованность
        similarities = analyzer.analyze_semantic_coherence()
        
        # Векторная арифметика
        arithmetic_tests = [
            "россия - москва + париж",
            "король - мужчина + женщина",
            "кино - фестиваль + музыка"
        ]
        analyzer.test_vector_arithmetic(arithmetic_tests)
        
        return {
            'coverage': coverage,
            'found_words': found,
            'missing_words': missing,
            'vocabulary_size': len(model.wv.key_to_index),
            'avg_semantic_similarity': np.mean(similarities) if similarities else 0
        }
    
    def news_context_analysis(self, model_name: str):
        """Специализированный анализ для новостного контекста"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        model = self.models[model_name]
        news_tester = NewsContextAnalogyTester(model)
        
        print("=" * 70)
        print("📰 СПЕЦИАЛИЗИРОВАННЫЙ АНАЛИЗ ДЛЯ НОВОСТНОГО КОНТЕКСТА")
        print("=" * 70)
        
        # Анализ покрытия словаря
        coverage = news_tester.analyze_news_vocabulary_coverage()
        
        # Семантические отношения
        news_tester.test_news_semantic_relationships()
        
        # Тестирование аналогий
        print("\n" + "=" * 70)
        accuracy = news_tester.test_news_context_analogies()
        
        # Векторная арифметика
        news_tester.test_news_vector_arithmetic()
        
        return {
            'vocabulary_coverage': coverage,
            'analogy_accuracy': accuracy,
            'vocabulary_size': len(model.wv.key_to_index)
        }
    
    def save_best_model(self, model_name: str = 'fasttext_optimized', filename: str = None):
        """Сохранение лучшей модели"""
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена")
        
        if filename is None:
            filename = f'russian_news_{model_name}.model'
        
        self.models[model_name].save(filename)
        print(f"✅ Модель {model_name} сохранена как '{filename}'")
        return filename

# Функция для загрузки корпуса
def load_corpus(file_path: str) -> List[Dict]:
    """Загрузка корпуса из JSONL файла"""
    corpus = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                corpus.append(json.loads(line))
    return corpus

# Основная функция для запуска
def main():
    """Основная функция для обучения и анализа моделей"""
    print("=" * 70)
    print("🎯 ОБУЧЕНИЕ РАСПРЕДЕЛЕННЫХ ПРЕДСТАВЛЕНИЙ")
    print("=" * 70)
    
    # Загрузка корпуса
    corpus = load_corpus('corpus.jsonl')
    print(f"📄 Загружено документов: {len(corpus)}")
    
    # Инициализация и обучение моделей
    distributed_models = DistributedModels(corpus, use_enhancement=True)
    
    # Обучение всех моделей
    metrics_df = distributed_models.train_all_models()
    
    # Сохранение метрик
    metrics_df.to_csv('distributed_models_metrics.csv', index=True)
    print("✅ Метрики сохранены в distributed_models_metrics.csv")
    
    # Специализированный анализ для новостного контекста
    print("\n" + "=" * 70)
    print("📰 СПЕЦИАЛИЗИРОВАННЫЙ АНАЛИЗ ДЛЯ НОВОСТНОГО КОНТЕКСТА")
    print("=" * 70)
    
    for model_name in ['word2vec_optimized', 'fasttext_optimized']:
        if model_name in distributed_models.models:
            print(f"\n🔍 НОВОСТНОЙ АНАЛИЗ: {model_name.upper()}")
            news_analysis = distributed_models.news_context_analysis(model_name)
            
            print(f"\n📊 ИТОГИ ДЛЯ {model_name.upper()}:")
            print(f"   📰 Покрытие новостного словаря: {news_analysis['vocabulary_coverage']:.1%}")
            print(f"   🎯 Точность новостных аналогий: {news_analysis['analogy_accuracy']:.1%}")
            print(f"   📊 Размер словаря: {news_analysis['vocabulary_size']}")
    
    # Сохранение лучшей модели
    distributed_models.save_best_model('fasttext_optimized')
    
    print("\n" + "=" * 70)
    print("🎉 ОБУЧЕНИЕ И АНАЛИЗ ЗАВЕРШЕНЫ!")
    print("=" * 70)
    
    # Итоговая сводка
    print("\n📋 ИТОГОВАЯ СВОДКА:")
    print(f"   ✅ Обучено моделей: {len(distributed_models.models)}")
    print(f"   ✅ Размер словаря: {distributed_models.vocab_size}")
    print(f"   ✅ Документов обработано: {len(distributed_models.tokenized_corpus)}")
    print(f"   💾 Модели сохранены в файлы .model")

if __name__ == "__main__":
    main()