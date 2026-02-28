from flask import Flask, render_template, request, jsonify, session
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re
import uuid

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Нужно для работы сессий

# Словарь для хранения истории сообщений разных пользователей
chat_histories = {}

# Инициализация моделей
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

generator = pipeline("text-generation", model="sberbank-ai/rugpt3medium_based_on_gpt2")
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")


def extract_film_title(generated_text: str) -> str:
    """Извлечение названия фильма из сгенерированного текста"""
    if not generated_text:
        return ""
    m = re.search(r'«([^»]{2,100})»', generated_text)
    if m:
        return m.group(1).strip()
    return generated_text.strip().splitlines()[0][:80].strip()


def generate_recommendation(mood):
    """Генерация рекомендации на основе настроения"""
    prompt = (f"Посоветуй только один популярный фильм для человека, у которого {mood} настроение."
              f" Напиши только название фильма, без описаний и комментариев.")
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.7,
        temperature=0.5,
        num_return_sequences=1
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()


def get_ai_response(user_message, user_id):
    """Получение ответа от AI с анализом настроения"""
    # Анализируем настроение сообщения пользователя
    sentiment_result = sentiment_analyzer(user_message)[0]
    label = sentiment_result["label"]
    confidence = sentiment_result["score"]

    # Определяем настроение
    if label == "POSITIVE":
        mood = "хорошее"
        mood_emoji = "😊"
    elif label == "NEGATIVE":
        mood = "плохое"
        mood_emoji = "😔"
    else:
        mood = "нейтральное"
        mood_emoji = "😐"

    # Генерируем рекомендацию фильма
    film_recommendation = extract_film_title(generate_recommendation(mood))

    # Формируем ответ
    response = {
        "sentiment_analysis": f"Анализ настроения: {mood_emoji} ({mood}, уверенность: {confidence:.2%})",
        "recommendation": f"🎬 Рекомендую посмотреть фильм: {film_recommendation}",
        "full_response": f"{mood_emoji} Похоже, у вас {mood} настроение.\n\n"
                         f"Основываясь на этом, я рекомендую вам посмотреть фильм: **{film_recommendation}**\n\n"
                         f"Надеюсь, он вам понравится! Хотите еще рекомендаций?"
    }

    return response


@app.route("/")
def index():
    """Главная страница чата"""
    # Создаем ID пользователя, если его нет
    if 'user_id' not in session:
        session['user_id'] = str(uuid.uuid4())
        chat_histories[session['user_id']] = []

    return render_template("chat.html", chat_history=chat_histories[session['user_id']])


@app.route("/send_message", methods=["POST"])
def send_message():
    """Обработка отправки сообщения"""
    user_id = session.get('user_id')
    if not user_id:
        return jsonify({"error": "Session expired"}), 400

    data = request.json
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Сохраняем сообщение пользователя в историю
    chat_histories[user_id].append({
        "role": "user",
        "content": user_message
    })

    # Получаем ответ от AI
    ai_response = get_ai_response(user_message, user_id)

    # Сохраняем ответ AI в историю
    chat_histories[user_id].append({
        "role": "assistant",
        "content": ai_response["full_response"],
        "sentiment": ai_response["sentiment_analysis"],
        "recommendation": ai_response["recommendation"]
    })

    return jsonify({
        "success": True,
        "response": ai_response["full_response"],
        "sentiment": ai_response["sentiment_analysis"],
        "recommendation": ai_response["recommendation"]
    })


@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    """Очистка истории чата"""
    user_id = session.get('user_id')
    if user_id and user_id in chat_histories:
        chat_histories[user_id] = []
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(debug=True)