import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from gensim.models import Word2Vec, FastText
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap.umap_ as umap
import random

class VectorSpaceExplorer:
    """Веб-интерфейс для исследования векторных пространств"""
    
    def __init__(self):
        self.model = None
        self.model_name = None
        self.vocab = []
        
        # Создаем демо-модель для прототипа
        self._create_demo_model()
    
    def _create_demo_model(self):
        """Создание демонстрационной модели с большим словарем русских слов"""
        try:
            # Расширенный набор тематических предложений
            sentences = []
            
            # География и города
            geo_sentences = [
                ["россия", "москва", "столица", "город", "кремль", "река", "волга"],
                ["санкт-петербург", "питер", "город", "нева", "эрмитаж", "культура"],
                ["париж", "франция", "европа", "город", "лувр", "эйфелева", "башня"],
                ["нью-йорк", "сша", "америка", "город", "небоскреб", "статуя", "свободы"],
                ["китай", "пекин", "азия", "страна", "великая", "стена", "экономика"],
                ["япония", "токио", "азия", "страна", "технологии", "сакура", "культура"],
                ["германия", "берлин", "европа", "страна", "автомобили", "бмв", "мерседес"],
                ["италия", "рим", "европа", "страна", "искусство", "пицца", "паста"],
                ["англия", "лондон", "европа", "страна", "королева", "биг-бен", "традиции"],
                ["испания", "мадрид", "европа", "страна", "футбол", "коррида", "танцы"]
            ]
            
            # Политика и власть
            politics_sentences = [
                ["путин", "президент", "власть", "кремль", "правительство", "политика"],
                ["байден", "сша", "президент", "америка", "белый", "дом", "демократия"],
                ["правительство", "министерство", "бюджет", "налоги", "законы", "государство"],
                ["парламент", "дума", "депутаты", "законы", "выборы", "голосование"],
                ["оппозиция", "протест", "митинг", "демонстрация", "требования", "власть"],
                ["дипломатия", "переговоры", "международные", "отношения", "посольство"],
                ["санкции", "экономика", "международные", "ограничения", "торговля"],
                ["война", "конфликт", "армия", "солдаты", "оружие", "безопасность"]
            ]
            
            # Культура и искусство
            culture_sentences = [
                ["кино", "фильм", "актер", "режиссер", "фестиваль", "премия", "оскар"],
                ["культура", "искусство", "музей", "театр", "выставка", "картина", "скульптура"],
                ["литература", "книга", "писатель", "поэт", "роман", "стихи", "проза"],
                ["музыка", "песня", "исполнитель", "композитор", "концерт", "альбом"],
                ["танец", "балет", "хореография", "движение", "ритм", "выступление"],
                ["архитектура", "здание", "строительство", "дизайн", "проект", "чертеж"],
                ["фотография", "камера", "снимок", "объектив", "композиция", "свет"],
                ["живопись", "художник", "краски", "полотно", "пейзаж", "портрет"]
            ]
            
            # Экономика и бизнес
            economy_sentences = [
                ["экономика", "деньги", "рубль", "доллар", "бизнес", "компания", "рынок"],
                ["банк", "кредит", "вклад", "процент", "ипотека", "финансы", "счет"],
                ["инфляция", "цены", "рост", "падение", "курс", "валюты", "обмен"],
                ["инвестиции", "капитал", "прибыль", "убыток", "акции", "биржа", "трейдинг"],
                ["нефть", "газ", "ресурсы", "добыча", "энергия", "топливо", "экспорт"],
                ["технологии", "инновации", "стартап", "венчурный", "капитал", "разработка"],
                ["торговля", "магазин", "покупка", "продажа", "клиент", "услуга", "товар"],
                ["работа", "зарплата", "карьера", "профессия", "навыки", "образование"]
            ]
            
            # Наука и образование
            science_sentences = [
                ["наука", "исследование", "ученый", "открытие", "лаборатория", "эксперимент"],
                ["образование", "университет", "студент", "преподаватель", "лекция", "экзамен"],
                ["школа", "учитель", "ученик", "урок", "домашнее", "задание", "оценка"],
                ["технологии", "компьютер", "программирование", "алгоритм", "данные", "информация"],
                ["медицина", "врач", "больница", "лечение", "диагноз", "здоровье", "пациент"],
                ["математика", "числа", "формулы", "уравнения", "теорема", "доказательство"],
                ["физика", "атом", "энергия", "законы", "эксперимент", "исследование"],
                ["химия", "элементы", "реакции", "молекулы", "лаборатория", "опыты"]
            ]
            
            # Спорт
            sport_sentences = [
                ["спорт", "футбол", "хоккей", "игра", "команда", "соревнование", "победа"],
                ["олимпиада", "медаль", "чемпионат", "рекорд", "атлет", "тренировка"],
                ["баскетбол", "мяч", "корзина", "площадка", "команда", "очки"],
                ["теннис", "ракетка", "мяч", "сет", "подача", "турнир"],
                ["плавание", "бассейн", "вода", "стиль", "дистанция", "рекорд"],
                ["бокс", "ринг", "перчатки", "поединок", "нокаут", "чемпион"],
                ["автоспорт", "гонки", "трасса", "скорость", "пилот", "победа"],
                ["шахматы", "доска", "фигуры", "ход", "стратегия", "турнир"]
            ]
            
            # Объединяем все предложения
            all_sentences = (geo_sentences + politics_sentences + culture_sentences + 
                           economy_sentences + science_sentences + sport_sentences)
            
            # Добавляем вариации для увеличения словаря
            for sentence in all_sentences:
                sentences.append(sentence)
                # Создаем вариации с синонимами
                if "россия" in sentence:
                    sentences.append([w.replace("россия", "родина") if w == "россия" else w for w in sentence])
                if "город" in sentence:
                    sentences.append([w.replace("город", "мегаполис") if w == "город" else w for w in sentence])
                if "страна" in sentence:
                    sentences.append([w.replace("страна", "государство") if w == "страна" else w for w in sentence])
            
            # Добавляем случайные комбинации для лучшей семантики
            for _ in range(500):
                base1 = random.choice(all_sentences)
                base2 = random.choice(all_sentences)
                if random.random() > 0.7:  # 30% chance to combine
                    new_sentence = list(set(base1[:3] + base2[:3]))
                    if len(new_sentence) >= 3:
                        sentences.append(new_sentence)
            
            # Создаем модель Word2Vec
            st.info("🔄 Создание демонстрационной модели...")
            self.model = Word2Vec(
                sentences=sentences,
                vector_size=150,
                window=8,
                min_count=1,
                workers=4,
                epochs=100,
                sg=1  # skip-gram
            )
            
            self.model_name = "Russian News Word2Vec 150D"
            
            # Создаем словарь для интерфейса
            all_words = list(self.model.wv.key_to_index.keys())
            # Фильтруем слова
            self.vocab = [word for word in all_words 
                         if len(word) > 2 and word.isalpha() and not word.isdigit()]
            
            # Сортируем по алфавиту для удобства
            self.vocab.sort()
            
            st.success(f"✅ Демо-модель успешно создана! Словарь: {len(self.vocab)} слов")
            
        except Exception as e:
            st.error(f"❌ Ошибка создания демо-модели: {e}")
            # Расширенный резервный словарь
            self.vocab = [
                "россия", "москва", "санкт-петербург", "новосибирск", "екатеринбург", "казань",
                "нижний новгород", "челябинск", "самара", "омск", "ростов", "уфа", "красноярск",
                "пермь", "воронеж", "волгоград", "краснодар", "саратов", "тюмень", "ижевск",
                "барнаул", "ульяновск", "владивосток", "ярославль", "иркутск", "томск", "оренбург",
                "кемерово", "новокузнецк", "рязань", "астрахань", "пенза", "липецк", "киров",
                "чебоксары", "калининград", "курск", "тверь", "ставрополь", "магнитогорск",
                "сочи", "тула", "брянск", "белгород", "курган", "архангельск", "владимир",
                "севастополь", "симферополь", "сургут", "чебоксары", "вологда", "саранск",
                "чебоксары", "мурманск", "калуга", "орёл", "смоленск", "чита", "владикавказ",
                "якутск", "харьков", "киев", "минск", "астана", "ташкент", "баку", "ереван",
                "тбилиси", "вильнюс", "рига", "таллин", "варшава", "прага", "будапешт", "бухарест",
                "софия", "белград", "загреб", "сараево", "подгорица", "приштина", "кишинев",
                "кишинев", "токио", "пекин", "сеул", "бангкок", "джакарта", "манила", "ханой",
                "куала-лумпур", "сингапур", "тайбэй", "гонконг", "макао", "дебрейт", "катманду",
                "коломбо", "дакка", "исламабад", "кабул", "тегеран", "багдад", "эрь-рияд", "дубай",
                "каир", "рабат", "алжир", "тунис", "триполи", "хараре", "дакар", "лагос", "аккра",
                "найроби", "аддис-абеба", "антананариву", "кампала", "дарес-салам", "луанда",
                "киншаса", "абуджа", "бамако", "ужгород", "ужгород", "ужгород", "ужгород"
            ]
    
    def render_sidebar(self):
        """Боковая панель с настройками"""
        st.sidebar.title("🔍 Анализ векторных пространств")
        
        if self.model:
            st.sidebar.markdown("### Модель")
            st.sidebar.success(f"✅ {self.model_name}")
            st.sidebar.info(f"Размерность: {self.model.vector_size}D")
            st.sidebar.info(f"Слов в словаре: {len(self.vocab)}")
        else:
            st.sidebar.warning("⚠️ Модель не загружена")
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Настройки визуализации")
        
        viz_method = st.sidebar.selectbox(
            "Метод визуализации:",
            ["t-SNE", "PCA", "UMAP"]
        )
        
        num_words = st.sidebar.slider(
            "Количество слов для визуализации:",
            min_value=50,
            max_value=1000,
            value=300
        )
        
        return viz_method, num_words
    
    # Остальные методы остаются без изменений...
    def render_vector_arithmetic(self):
        """Интерфейс векторной арифметики"""
        st.header("🧮 Векторная арифметика")
        
        if not self.model:
            st.warning("Модель не загружена. Невозможно выполнить вычисления.")
            return
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### Калькулятор аналогий")
            expression = st.text_input(
                "Введите выражение:",
                value="россия - москва + париж",
                help="Формат: слово1 - слово2 + слово3"
            )
            
            topn = st.slider("Количество результатов:", 1, 20, 10, key="arithmetic_topn")
            
            if st.button("Вычислить", type="primary", key="calc_btn"):
                if expression:
                    with st.spinner("Вычисление..."):
                        try:
                            result = self._compute_vector_arithmetic(expression, topn)
                            if result:
                                self._display_arithmetic_results(expression, result)
                            else:
                                st.error("Не удалось вычислить выражение")
                        except Exception as e:
                            st.error(f"Ошибка: {e}")
        
        with col2:
            st.markdown("### Примеры")
            examples = [
                "россия - москва + париж",
                "путин - россия + сша",
                "рубль - россия + доллар",
                "кино - россия + франция",
                "футбол - россия + бразилия"
            ]
            
            for example in examples:
                if st.button(example, key=f"ex_{hash(example)}"):
                    st.session_state.expression = example
    
    def _compute_vector_arithmetic(self, expression, topn=10):
        """Вычисление векторной арифметики"""
        if not self.model:
            return None
            
        parts = expression.split()
        
        # Проверяем корректный формат: слово1 - слово2 + слово3
        if len(parts) == 5 and parts[1] == '-' and parts[3] == '+':
            try:
                word1, word2, word3 = parts[0], parts[2], parts[4]
                
                # Проверяем наличие слов в словаре
                for word in [word1, word2, word3]:
                    if word not in self.model.wv.key_to_index:
                        raise Exception(f"Слово '{word}' не найдено в словаре")
                
                # Вычисляем: word3 + word2 - word1
                result = self.model.wv.most_similar(
                    positive=[word3, word2],
                    negative=[word1],
                    topn=topn
                )
                return result
            except Exception as e:
                raise Exception(f"Ошибка вычисления: {e}")
        else:
            raise Exception("Неверный формат выражения. Используйте: слово1 - слово2 + слово3")
    
    def _display_arithmetic_results(self, expression, results):
        """Отображение результатов векторной арифметики"""
        st.success("✅ Результаты вычисления:")
        
        # Таблица результатов
        df = pd.DataFrame(results, columns=["Слово", "Сходство"])
        st.dataframe(df, use_container_width=True)
        
        # Визуализация
        fig, ax = plt.subplots(figsize=(10, 6))
        words = [word for word, score in results]
        scores = [score for word, score in results]
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(words)))
        bars = ax.barh(words, scores, color=colors)
        
        ax.set_xlabel("Косинусное сходство")
        ax.set_title(f"Результаты: {expression}")
        ax.grid(True, alpha=0.3)
        
        # Добавляем значения на столбцы
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{width:.3f}', ha='left', va='center')
        
        st.pyplot(fig)
    
    def render_semantic_similarity(self):
        """Интерфейс анализа семантического сходства"""
        st.header("📊 Анализ семантического сходства")
        
        if not self.model:
            st.warning("Модель не загружена. Невозможно вычислить сходство.")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            word1 = st.text_input("Первое слово:", value="россия", key="sim_word1")
            word2 = st.text_input("Второе слово:", value="москва", key="sim_word2")
            
            if st.button("Вычислить сходство", key="sim_btn"):
                if word1 and word2:
                    try:
                        similarity = self._compute_similarity(word1, word2)
                        self._display_similarity_results(word1, word2, similarity)
                    except Exception as e:
                        st.error(f"Ошибка: {e}")
        
        with col2:
            st.markdown("### Популярные пары")
            pairs = [
                ("россия", "москва"),
                ("кино", "фестиваль"),
                ("культура", "искусство"),
                ("путин", "президент"),
                ("футбол", "спорт"),
                ("экономика", "деньги")
            ]
            
            for w1, w2 in pairs:
                if st.button(f"{w1} - {w2}", key=f"pair_{w1}_{w2}"):
                    st.session_state.sim_word1 = w1
                    st.session_state.sim_word2 = w2
    
    def _compute_similarity(self, word1, word2):
        """Вычисление семантического сходства"""
        if not self.model:
            raise Exception("Модель не загружена")
            
        if word1 not in self.model.wv.key_to_index:
            raise Exception(f"Слово '{word1}' не найдено в словаре")
        if word2 not in self.model.wv.key_to_index:
            raise Exception(f"Слово '{word2}' не найдено в словаре")
        
        return self.model.wv.similarity(word1, word2)
    
    def _display_similarity_results(self, word1, word2, similarity):
        """Отображение результатов сходства"""
        # Датчик сходства
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=similarity,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Сходство: {word1} - {word2}"},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.3], 'color': "lightcoral"},
                    {'range': [0.3, 0.7], 'color': "lightyellow"},
                    {'range': [0.7, 1], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.9
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
        # Оценка сходства
        if similarity > 0.7:
            st.success("✅ Высокое семантическое сходство")
        elif similarity > 0.4:
            st.warning("⚠️ Умеренное семантическое сходство")
        else:
            st.error("❌ Низкое семантическое сходство")
    
    def render_nearest_neighbors(self):
        """Интерфейс поиска ближайших соседей"""
        st.header("🔍 Поиск похожих слов")
        
        if not self.model:
            st.warning("Модель не загружена. Невозможно найти похожие слова.")
            return
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            word = st.text_input("Введите слово:", value="культура", key="neighbors_word")
            topn = st.slider("Количество соседей:", 1, 20, 10, key="neighbors_topn")
            
            if st.button("Найти похожие слова", key="neighbors_btn"):
                if word:
                    with st.spinner("Поиск..."):
                        try:
                            neighbors = self._find_nearest_neighbors(word, topn)
                            self._display_neighbors_results(word, neighbors)
                        except Exception as e:
                            st.error(f"Ошибка: {e}")
        
        with col2:
            st.markdown("### Примеры слов")
            test_words = ["культура", "искусство", "кино", "россия", "путин", "футбол", "экономика"]
            
            for test_word in test_words:
                if st.button(test_word, key=f"btn_{test_word}"):
                    st.session_state.neighbors_word = test_word
    
    def _find_nearest_neighbors(self, word, topn):
        """Поиск ближайших соседей"""
        if not self.model:
            raise Exception("Модель не загружена")
            
        if word not in self.model.wv.key_to_index:
            raise Exception(f"Слово '{word}' не найдено в словаре")
        
        return self.model.wv.most_similar(word, topn=topn)
    
    def _display_neighbors_results(self, word, neighbors):
        """Отображение результатов поиска соседей"""
        st.success(f"✅ Слова, похожие на '{word}':")
        
        # Таблица результатов
        df = pd.DataFrame(neighbors, columns=["Слово", "Сходство"])
        st.dataframe(df, use_container_width=True)
        
        # Визуализация
        fig, ax = plt.subplots(figsize=(12, 6))
        
        words = [word for word, score in neighbors]
        scores = [score for word, score in neighbors]
        y_pos = np.arange(len(words))
        
        bars = ax.barh(y_pos, scores)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words)
        ax.set_xlabel("Косинусное сходство")
        ax.set_title(f"Слова, похожие на '{word}'")
        ax.grid(True, alpha=0.3)
        
        # Добавляем значения
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{width:.3f}', ha='left', va='center')
        
        st.pyplot(fig)
    
    def render_vector_visualization(self, viz_method, num_words):
        """Визуализация векторного пространства"""
        st.header("🌌 Визуализация векторного пространства")
        
        if not self.model:
            st.warning("Модель не загружена. Невозможно создать визуализацию.")
            return
        
        # Безопасный выбор слов для визуализации
        safe_default_words = ["россия", "москва", "кино", "культура", "путин", "сша", "футбол", "экономика"]
        
        # Фильтруем только те слова, которые есть в словаре
        available_words = [word for word in self.vocab if word in self.model.wv.key_to_index]
        
        st.info(f"📊 Доступно слов для визуализации: {len(available_words)}")
        
        # Выбираем слова по умолчанию, которые точно есть в available_words
        default_words = []
        for word in safe_default_words:
            if word in available_words and len(default_words) < 6:
                default_words.append(word)
        
        if len(default_words) < 2:
            st.error("Недостаточно слов для визуализации по умолчанию")
            return
        
        # Выбор слов для визуализации
        selected_words = st.multiselect(
            "Выберите слова для визуализации:",
            available_words[:num_words],
            default=[]
        )
        
        # Если ничего не выбрано, используем слова по умолчанию
        if not selected_words:
            selected_words = default_words
            st.info(f"🔄 Используются слова по умолчанию: {', '.join(default_words)}")
        
        if len(selected_words) < 2:
            st.warning("Выберите хотя бы 2 слова для визуализации")
            return
        
        if st.button("Визуализировать", key="viz_btn"):
            with st.spinner("Создание визуализации..."):
                try:
                    self._create_vector_visualization(selected_words, viz_method)
                except Exception as e:
                    st.error(f"Ошибка визуализации: {e}")
    
    def _create_vector_visualization(self, words, method):
        """Создание визуализации векторного пространства"""
        # Получаем векторы
        vectors = []
        valid_words = []
        
        for word in words:
            if word in self.model.wv.key_to_index:
                vectors.append(self.model.wv[word])
                valid_words.append(word)
        
        if len(vectors) < 2:
            st.error("Недостаточно слов для визуализации")
            return
        
        vectors = np.array(vectors)
        
        # Снижение размерности
        if method == "t-SNE":
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(vectors)-1))
        elif method == "PCA":
            reducer = PCA(n_components=2, random_state=42)
        else:  # UMAP
            reducer = umap.UMAP(n_components=2, random_state=42)
        
        reduced_vectors = reducer.fit_transform(vectors)
        
        # Создание scatter plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        scatter = ax.scatter(
            reduced_vectors[:, 0], 
            reduced_vectors[:, 1],
            alpha=0.7,
            s=100,
            cmap='viridis'
        )
        
        # Добавляем подписи
        for i, word in enumerate(valid_words):
            ax.annotate(
                word,
                (reduced_vectors[i, 0], reduced_vectors[i, 1]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=10,
                alpha=0.8
            )
        
        ax.set_title(f"Визуализация векторного пространства ({method})")
        ax.set_xlabel("Компонента 1")
        ax.set_ylabel("Компонента 2")
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        
        # Матрица сходств
        st.subheader("Матрица семантических сходств")
        similarity_matrix = np.zeros((len(valid_words), len(valid_words)))
        
        for i, word1 in enumerate(valid_words):
            for j, word2 in enumerate(valid_words):
                similarity_matrix[i, j] = self.model.wv.similarity(word1, word2)
        
        # Визуализация heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            similarity_matrix,
            annot=True,
            fmt='.2f',
            xticklabels=valid_words,
            yticklabels=valid_words,
            cmap='viridis',
            ax=ax
        )
        ax.set_title("Матрица косинусных сходств")
        st.pyplot(fig)
    
    def render_model_info(self):
        """Информация о модели"""
        st.header("ℹ️ Информация о модели")
        
        if not self.model:
            st.warning("Модель не загружена")
            return
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Размерность", f"{self.model.vector_size}D")
            st.metric("Размер словаря", f"{len(self.vocab)}")
        
        with col2:
            st.metric("Архитектура", "Word2Vec Skip-gram")
            st.metric("Окно контекста", "8")
        
        with col3:
            st.metric("Эпох обучения", "100")
            st.metric("Min Count", "1")
        
        # Примеры работы модели
        st.subheader("🔍 Примеры работы модели")
        
        test_words = ["культура", "россия", "кино", "путин", "футбол", "экономика"]
        for word in test_words:
            if word in self.model.wv.key_to_index:
                try:
                    similar = self.model.wv.most_similar(word, topn=5)
                    st.write(f"**{word}**: {[w for w, s in similar]}")
                except:
                    st.write(f"**{word}**: ошибка получения похожих слов")
    
    def render_dashboard(self):
        """Основной метод рендеринга дашборда"""
        st.set_page_config(
            page_title="Анализ векторных пространств",
            page_icon="🔍",
            layout="wide"
        )
        
        st.title("🔍 Анализ векторных пространств")
        st.markdown("Интерактивное исследование семантических представлений слов")
        
        # Боковая панель
        viz_method, num_words = self.render_sidebar()
        
        # Основное содержимое
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🧮 Векторная арифметика", 
            "🔍 Похожие слова",
            "📊 Семантическое сходство", 
            "🌌 Визуализация",
            "ℹ️ О модели"
        ])
        
        with tab1:
            self.render_vector_arithmetic()
        
        with tab2:
            self.render_nearest_neighbors()
        
        with tab3:
            self.render_semantic_similarity()
        
        with tab4:
            self.render_vector_visualization(viz_method, num_words)
        
        with tab5:
            self.render_model_info()

# Основное приложение Streamlit
def main():
    try:
        explorer = VectorSpaceExplorer()
        explorer.render_dashboard()
    except Exception as e:
        st.error(f"Критическая ошибка: {e}")

if __name__ == "__main__":
    main()