import streamlit as st
import json
import numpy as np
import os

# ==========================================
# КОНФИГУРАЦИЯ: Список калькуляторов и их файлов
# ==========================================
# Укажите правильные названия вкладок и имена ваших JSON файлов
MODELS_CONFIG = [
    {"tab_name": "Прогнозирование летального исхода у пациентов с бактериальными менингитами", "file": "model_1.json"},
    {"tab_name": "Прогнозирование летального исхода в первые сутки госпитализации у пациентов с бактериальными менингитами", "file": "model_2.json"},
    {"tab_name": "Прогнозирование летального исхода в течение первых трех суток госпитализации у пациентов с бактериальными менингитами", "file": "model_3.json"},
    {"tab_name": "Прогнозирование летального исхода после трех суток госпитализации у пациентов с бактериальными менингитами", "file": "model_4.json"} # Замените название, если нужно
]

# ==========================================
# ЗАГРУЗКА ПАРАМЕТРОВ МОДЕЛИ
# ==========================================
@st.cache_data
def load_params(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

# ==========================================
# ФУНКЦИЯ ОТРИСОВКИ ОДНОГО КАЛЬКУЛЯТОРА
# ==========================================
def render_calculator(tab_obj, model_name, params):
    with tab_obj:
        st.header(model_name)
        
        if params is None:
            st.error(f"Файл не найден. Загрузите JSON файл в репозиторий GitHub.")
            return

        st.markdown("Введите показатели пациента для расчета вероятности неблагоприятного исхода.")

        feature_names = params['feature_names']
        coefficients = params['coefficients']
        intercept = params['intercept']
        orig_medians = params['orig_medians']
        inverted_features = params.get('inverted_features', [])
        orig_min_max = params.get('orig_min_max', {})
        prob_low = params['prob_low']
        prob_high = params['prob_high']

        # Создаем колонки
        cols = st.columns(3)
        user_inputs = {}

        for i, feat in enumerate(feature_names):
            col = cols[i % 3]
            default_val = orig_medians[i]
            min_val = orig_min_max.get(feat, [None, None])[0]
            max_val = orig_min_max.get(feat, [None, None])[1]
            
            if isinstance(default_val, float):
                step, fmt = 0.01, "%.2f"
            else:
                step, fmt = 1.0, "%d"

            with col:
                user_inputs[feat] = st.number_input(
                    label=f"{feat}",
                    min_value=float(min_val) if min_val is not None else None,
                    max_value=float(max_val) if max_val is not None else None,
                    value=float(default_val),
                    step=step,
                    format=fmt,
                    key=f"{model_name}_{feat}" # Уникальный ключ для каждого поля
                )

        # Расчет
        if st.button(f"Рассчитать риск ({model_name})", type="primary", use_container_width=True):
            linear_predictor = intercept
            for i, feat in enumerate(feature_names):
                val = user_inputs[feat]
                if feat in inverted_features:
                    val_transformed = -val
                else:
                    val_transformed = val
                linear_predictor += coefficients[i] * val_transformed
            
            probability = 1 / (1 + np.exp(-linear_predictor))
            
            st.divider()
            prob_percent = probability * 100
            st.metric(label="Прогнозируемая вероятность летального исхода", value=f"{prob_percent:.1f}%")
            
            if probability < prob_low:
                risk_group, risk_color, risk_emoji = "НИЗКИЙ РИСК", "green", "✅"
                recommendation = "Возможно продолжение наблюдения в отделении, отказ от избыточных инвазивных процедур."
            elif probability >= prob_high:
                risk_group, risk_color, risk_emoji = "ВЫСОКИЙ РИСК", "red", "🔴"
                recommendation = "Рекомендуется немедленная госпитализация в ОРИТ, проведение инвазивного мониторинга, интенсивной терапии."
            else:
                risk_group, risk_color, risk_emoji = "УМЕРЕННЫЙ РИСК", "orange", "⚠️"
                recommendation = "Необходима госпитализация с интенсивным мониторингом, готовность к эскалации терапии."
                
            st.markdown(f"<h2 style='text-align: center; color: {risk_color};'>{risk_emoji} {risk_group}</h2>", unsafe_allow_html=True)
            st.info(f"**Рекомендация:**\n\n{recommendation}")
            
            with st.expander("Пороги стратификации"):
                st.markdown(f"""
                * **Низкий риск:** вероятность < {prob_low*100:.1f}%
                * **Умеренный риск:** вероятность от {prob_low*100:.1f}% до {prob_high*100:.1f}%
                * **Высокий риск:** вероятность ≥ {prob_high*100:.1f}%
                """)

# ==========================================
# ГЛАВНЫЙ ИНТЕРФЕЙС
# ==========================================
st.set_page_config(page_title="Прогноз летальности", page_icon="⚕️", layout="wide")
st.title("⚕️ Калькуляторы прогноза летального исхода")

# Создаем вкладки
tab_names = [cfg["tab_name"] for cfg in MODELS_CONFIG]
tabs = st.tabs(tab_names)

# Заполняем каждую вкладку
for i, tab in enumerate(tabs):
    cfg = MODELS_CONFIG[i]
    params = load_params(cfg["file"])
    render_calculator(tab, cfg["tab_name"], params)
