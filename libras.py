import cv2
import mediapipe as mp
from google.colab.patches import cv2_imshow # Usa a função de display de imagem do Colab
from IPython.display import display, Javascript
from google.colab.output import eval_js
from base64 import b64decode

# --- Função para capturar uma foto usando JavaScript ---
def take_photo(filename='photo.jpg', quality=0.8):
  js = Javascript('''
    async function takePhoto(quality) {
      const div = document.createElement('div');
      const capture = document.createElement('button');
      capture.textContent = 'Capturar Foto';
      div.appendChild(capture);

      const video = document.createElement('video');
      video.style.display = 'block';
      const stream = await navigator.mediaDevices.getUserMedia({video: true});

      document.body.appendChild(div);
      div.appendChild(video);
      video.srcObject = stream;
      await video.play();

      // Redimensiona a saída para economizar largura no Colab
      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);

      // Espera o clique no botão
      await new Promise((resolve) => capture.onclick = resolve);

      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      stream.getVideoTracks()[0].stop();
      div.remove();
      return canvas.toDataURL('image/jpeg', quality);
    }
    ''')
  display(js)
  data = eval_js('takePhoto({})'.format(quality))
  binary = b64decode(data.split(',')[1])
  with open(filename, 'wb') as f:
    f.write(binary)
  return filename

# --- Início do Processamento com MediaPipe ---

# Tenta capturar uma foto
try:
  filename = take_photo('photo.jpg')
  print('Foto salva em {}'.format(filename))

  # Lê a imagem que foi capturada
  image = cv2.imread(filename)
  if image is None:
      raise Exception("Não foi possível ler a imagem.")

  # Inicializa o MediaPipe
  mp_drawing = mp.solutions.drawing_utils
  mp_hands = mp.solutions.hands
  hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

  # Processa a imagem
  image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  results = hands.process(image_rgb)

  # Desenha os landmarks na imagem
  if results.multi_hand_landmarks:
      print("Mão detectada!")
      annotated_image = image.copy()
      for hand_landmarks in results.multi_hand_landmarks:
          mp_drawing.draw_landmarks(annotated_image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
      # Mostra a imagem processada
      cv2_imshow(annotated_image)
  else:
      print("Nenhuma mão foi detectada na foto.")
      # Mostra a imagem original
      cv2_imshow(image)

  hands.close()

except Exception as err:
  print(str(err))