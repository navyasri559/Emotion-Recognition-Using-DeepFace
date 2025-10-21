import cv2
from deepface import DeepFace


cap = cv2.VideoCapture(0)


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


cv2.namedWindow('Emotion Recognition', cv2.WINDOW_NORMAL)


fullscreen = False
minimized = False

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame. Exiting...")
        break


    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    faces = face_cascade.detectMultiScale(gray, 1.1, 4)


    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)


        face = frame[y:y + h, x:x + w]

        try:

            result = DeepFace.analyze(face, actions=['emotion'], enforce_detection=False)
            predicted_emotion = result[0]['dominant_emotion']
            confidence = result[0]['emotion'][predicted_emotion]


            label = f"{predicted_emotion} ({confidence * 100:.2f}%)"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        except Exception as e:
            print(f"Error during emotion prediction: {e}")


    if not minimized:
        cv2.imshow('Emotion Recognition', frame)


    if cv2.getWindowProperty('Emotion Recognition', cv2.WND_PROP_VISIBLE) < 1:
        break




    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('f'):
        fullscreen = not fullscreen
        minimized = False
        if fullscreen:
            cv2.setWindowProperty('Emotion Recognition', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty('Emotion Recognition', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
    elif key == ord('m'):
        minimized = True
        cv2.setWindowProperty('Emotion Recognition', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)


cap.release()
cv2.destroyAllWindows()