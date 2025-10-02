# app.py FINAL Y CORREGIDO

import sys
import subprocess
import os
from werkzeug.utils import secure_filename

def instalar_paquetes():
    paquetes_requeridos = ['flask', 'pandas', 'nltk', 'scikit-learn']
    for paquete in paquetes_requeridos:
        try:
            __import__(paquete)
        except ImportError:
            print(f"📦 El paquete '{paquete}' no está instalado. Instalando ahora...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", paquete])
            except subprocess.CalledProcessError as e:
                print(f"❌ Error al instalar '{paquete}': {e}")
                sys.exit(1)
print("--- Verificando dependencias ---")
instalar_paquetes()
print("--- Todas las dependencias están listas ---\n")

from flask import Flask, render_template, request, jsonify
import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.snowball import SnowballStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

modelo = None
vectorizer = None
metricas_globales = {}
stemmer = SnowballStemmer('spanish')
UMBRAL_SPAM = 0.59

print("--- Verificando recursos de NLTK ---")
try:
    stopwords.words('spanish')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
print("--- Recursos de NLTK listos ---\n")

def preprocesar_texto(texto):
    if not isinstance(texto, str): return ""
    texto = texto.lower()
    texto = re.sub(r'[^\w\s]', '', texto)
    palabras = word_tokenize(texto, language='spanish')
    stop_words_es = set(stopwords.words('spanish'))
    palabras_filtradas_stemmed = [
        stemmer.stem(w) for w in palabras if w not in stop_words_es and w.isalnum()
    ]
    return " ".join(palabras_filtradas_stemmed)

def entrenar_modelo_desde_csv(filepath):
    global modelo, vectorizer, metricas_globales
    print(f"🔄 Entrenando modelo con el dataset: {filepath}")
    try:
        df = pd.read_csv(filepath, header=None)
        if len(df.columns) == 1:
            df_split = df.iloc[1:, 0].str.rsplit(',', n=1, expand=True)
            df_split.columns = ['Email', 'Etiqueta']
            df = df_split
        else:
            df.columns = ['Email', 'Etiqueta']
            df = df.iloc[1:]

        df['Etiqueta'] = df['Etiqueta'].str.strip().map({'spam': 1, 'ham': 0})
        df = df.dropna(subset=['Email', 'Etiqueta'])
        df['Etiqueta'] = df['Etiqueta'].astype(int)
        df['Email_Procesado'] = df['Email'].apply(preprocesar_texto)

        X = df['Email_Procesado']
        y = df['Etiqueta']
        if len(y.unique()) < 2:
             raise ValueError("El dataset necesita tener al menos un ejemplo de 'spam' y uno de 'ham'.")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
        )

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        X_train_vector = vectorizer.fit_transform(X_train)
        X_test_vector = vectorizer.transform(X_test)

        modelo = LogisticRegression(random_state=42, max_iter=1000)
        modelo.fit(X_train_vector, y_train)

        y_pred = modelo.predict(X_test_vector)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        metricas_globales = {
            'accuracy': round(accuracy * 100, 2), 'precision': round(precision * 100, 2),
            'recall': round(recall * 100, 2), 'f1_score': round(f1 * 100, 2),
            'total_emails': len(df), 'spam_count': int(df['Etiqueta'].sum()),
            'ham_count': int(len(df) - df['Etiqueta'].sum())
        }
        
        print("\n=== ✅ MODELO MEJORADO (RE)ENTRENADO CON ÉXITO ===")
        print(f"Precisión General: {metricas_globales['accuracy']}%")
        print("-" * 30)
    except Exception as e:
        print(f"❌ Error al entrenar el modelo: {e}")

default_dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_default.csv')
if not os.path.exists(default_dataset_path):
    default_data_str = "mensaje,tipo\n¡Ganaste un premio!,spam\nConfirmación de reunión,ham\nUrgente: Tu cuenta ha sido bloqueada,spam\nAdjunto el documento solicitado,ham"
    with open(default_dataset_path, 'w', encoding='utf-8') as f:
        f.write(default_data_str)
    
custom_dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_personalizado.csv')
if os.path.exists(custom_dataset_path):
    entrenar_modelo_desde_csv(custom_dataset_path)
else:
    entrenar_modelo_desde_csv(default_dataset_path)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analizar', methods=['POST'])
def analizar():
    try:
        data = request.get_json()
        correo = data.get('correo', '')
        if not correo.strip():
            return jsonify({'error': 'Por favor ingresa un título de correo'}), 400
        
        correo_procesado = preprocesar_texto(correo)
        correo_vector = vectorizer.transform([correo_procesado])
        
        prediccion_probabilidad = modelo.predict_proba(correo_vector)[0]
        probabilidad_spam = prediccion_probabilidad[1]
        
        es_spam_final = probabilidad_spam >= UMBRAL_SPAM
        
        resultado = {
            'correo_original': correo,
            'es_spam': bool(es_spam_final),
            'probabilidad_spam': round(probabilidad_spam * 100, 2),
            'probabilidad_ham': round(prediccion_probabilidad[0] * 100, 2),
            'confianza': round(max(prediccion_probabilidad) * 100, 2),
            'clasificacion': 'SPAM' if es_spam_final else 'HAM'
        }
        
        return jsonify(resultado)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/metricas', methods=['GET'])
def metricas():
    return jsonify(metricas_globales)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'datasetFile' not in request.files: return jsonify({'error': 'No se encontró el archivo'}), 400
    file = request.files['datasetFile']
    if file.filename == '': return jsonify({'error': 'No se seleccionó ningún archivo'}), 400

    if file and file.filename.endswith('.csv'):
        try:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_personalizado.csv')
            file.save(filepath)
            entrenar_modelo_desde_csv(filepath)
            return jsonify({
                'message': '¡Dataset subido y modelo mejorado re-entrenado con éxito!',
                'new_metrics': metricas_globales
            })
        except Exception as e:
            return jsonify({'error': f'Ocurrió un error al procesar el archivo: {e}'}), 500
    else:
        return jsonify({'error': 'Formato de archivo no válido. Por favor, sube un archivo .csv'}), 400

if __name__ == '__main__':
    print("\nIniciando servidor en http://localhost:5000")
    app.run(debug=True, port=5000)