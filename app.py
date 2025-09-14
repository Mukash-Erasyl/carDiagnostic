from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import requests

app = Flask(__name__, template_folder='templates')

UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed'

# Убедитесь, что папки существуют
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# URL сервера FastAPI
SERVER_URL = "http://localhost:8085/upload"


@app.route('/')
def index():
    print("Rendering index.html")
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_image():
    # Получение файла с формы
    if 'image' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    # Сохранение файла
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # Получение дополнительных данных из формы
    model_name = request.form.get('model_name', '')
    additional_info = request.form.get('additional_info', '')

    # Отправка изображения на сервер для анализа
    try:
        with open(file_path, 'rb') as f:
            files = {'photo': (file.filename, f, file.content_type)}
            data = {
                'model_name': model_name,
                'additionalInfo': additional_info
            }
            response = requests.post(SERVER_URL, files=files, data=data)

        result = response.json()

        if response.status_code == 200:
            return render_template('result.html', result=result, image_path=file.filename)
        else:
            return jsonify({"error": "Error analyzing image", "details": result}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route('/processed/<filename>')
def processed_file(filename):
    return send_from_directory(PROCESSED_FOLDER, filename)


if __name__ == '__main__':
    app.run(debug=True, port=5000)