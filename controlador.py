# 1. Importação das bibliotecas necessárias
import cv2
import numpy as np
import logging
from keras.models import load_model
from PIL import Image, ImageOps

# --- CONFIGURAÇÃO DO LOG ---
# Objetivo: Salvar cada detecção em um arquivo de log.
# Critério: Logs com data/hora e gesto identificado.
logging.basicConfig(
    filename='logs_dos_gestos.log',      # Nome do arquivo de log
    level=logging.INFO,                  # Nível de log (INFO, DEBUG, etc.)
    format='%(asctime)s - %(message)s',  # Formato da mensagem
    datefmt='%d/%m/%Y %H:%M:%S'           # Formato da data e hora
)

# --- CARREGAMENTO DO MODELO E LABELS ---
# Desabilita notação científica para clareza na exibição dos resultados
np.set_printoptions(suppress=True)

# Carrega o modelo treinado (.h5) e as labels (.txt)
model = load_model("keras_Model.h5", compile=False)
class_names = open("labels.txt", "r", encoding="utf-8").readlines()

# --- CAPTURA DE VÍDEO E RECONHECIMENTO ---
# Inicia a captura de vídeo pela webcam padrão (índice 0)
camera = cv2.VideoCapture(0)

print("Iniciando reconhecimento de gestos... Pressione 'q' para sair.")

while True:
    # Captura um frame (uma imagem) da webcam
    ret, frame = camera.read()
    if not ret:
        print("Erro: Não foi possível capturar a imagem da câmera.")
        break

    # Exibe a imagem da webcam em uma janela chamada "Webcam"
    cv2.imshow("Webcam", frame)

    # --- PREPARAÇÃO DO FRAME PARA PREDIÇÃO ---
    # Converte o frame do OpenCV (BGR) para uma imagem PIL (RGB)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Redimensiona e corta a imagem para o tamanho que o modelo espera (224x224)
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    # Transforma a imagem em um array numpy
    image_array = np.asarray(image)

    # Normaliza a imagem (converte os valores dos pixels para um intervalo de -1 a 1)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    # Cria o array final que será enviado para o modelo
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array

    # --- PREDIÇÃO E REGISTRO NO LOG ---
    # Realiza a predição usando o modelo
    prediction = model.predict(data, verbose=0)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    # Apenas considera a predição se a confiança for alta (ex: > 95%)
    # Isso evita registrar logs para gestos incertos. Ajuste o valor conforme necessário.
    if confidence_score > 0.95:
        # Limpa o nome da classe para remover o número e a quebra de linha (ex: "0 GestoA\n" -> "GestoA")
        gesto_identificado = class_name[2:].strip()

        # Monta a mensagem que será salva no log
        log_message = f"Gesto Detectado: {gesto_identificado} | Confiança: {confidence_score:.2%}"

        # Imprime no console para feedback em tempo real
        print(log_message)

        # **Registra a informação no arquivo de log, cumprindo o objetivo da tarefa!**
        logging.info(log_message)

    # Aguarda a tecla 'q' ser pressionada para encerrar o programa
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Libera a câmera e fecha todas as janelas do OpenCV ao sair do loop
camera.release()
cv2.destroyAllWindows()

print("\nPrograma encerrado. Verifique o arquivo 'logs_dos_gestos.log' na pasta do projeto.")